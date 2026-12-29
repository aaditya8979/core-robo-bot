import ApplicationServices
import Cocoa
import Foundation

private let dirScalars = CharacterSet(
    charactersIn: "\u{200E}\u{200F}\u{202A}\u{202B}\u{202C}\u{202D}\u{202E}\u{2066}\u{2067}\u{2068}\u{2069}"
)

private func cleanStr(_ s: String) -> String {
    let filtered = s.unicodeScalars.filter { !dirScalars.contains($0) }
    return String(filtered).trimmingCharacters(in: .whitespacesAndNewlines)
}

private func attrString(_ el: AXUIElement, _ key: CFString) -> String {
    var ref: CFTypeRef?
    guard AXUIElementCopyAttributeValue(el, key, &ref) == .success, let s = ref as? String else {
        return ""
    }
    return cleanStr(s)
}

private func attrFrame(_ el: AXUIElement) -> (Int, Int, Int, Int)? {
    var posRef: CFTypeRef?
    var sizeRef: CFTypeRef?
    guard AXUIElementCopyAttributeValue(el, kAXPositionAttribute as CFString, &posRef) == .success,
          AXUIElementCopyAttributeValue(el, kAXSizeAttribute as CFString, &sizeRef) == .success,
          let posVal = posRef, let sizeVal = sizeRef,
          CFGetTypeID(posVal) == AXValueGetTypeID(),
          CFGetTypeID(sizeVal) == AXValueGetTypeID()
    else { return nil }
    var pt = CGPoint.zero
    var sz = CGSize.zero
    AXValueGetValue(posVal as! AXValue, .cgPoint, &pt)
    AXValueGetValue(sizeVal as! AXValue, .cgSize, &sz)
    return (Int(pt.x + sz.width / 2.0), Int(pt.y + sz.height / 2.0), Int(sz.width), Int(sz.height))
}

private func findRunningApp(_ target: String) -> NSRunningApplication? {
    let cleanTarget = cleanStr(target).lowercased()
    guard !cleanTarget.isEmpty else {
        return NSWorkspace.shared.frontmostApplication
    }
    let regular = NSWorkspace.shared.runningApplications.filter { $0.activationPolicy == .regular }
    if let exact = regular.first(where: { cleanStr($0.localizedName ?? "").lowercased() == cleanTarget }) {
        return exact
    }
    if let contains = regular.first(where: { cleanStr($0.localizedName ?? "").lowercased().contains(cleanTarget) }) {
        return contains
    }
    return nil
}

private func ensureAppWindow(_ targetApp: String) -> NSRunningApplication? {
    var app = findRunningApp(targetApp)
    let cleanTarget = cleanStr(targetApp)
    if app == nil && !cleanTarget.isEmpty {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/open")
        proc.arguments = ["-a", cleanTarget]
        try? proc.run()
        proc.waitUntilExit()
        usleep(450_000)
        app = findRunningApp(cleanTarget)
    }
    guard let resolved = app else { return nil }
    if !cleanTarget.isEmpty {
        let appEl = AXUIElementCreateApplication(resolved.processIdentifier)
        var winsRef: CFTypeRef?
        AXUIElementCopyAttributeValue(appEl, kAXWindowsAttribute as CFString, &winsRef)
        if ((winsRef as? [AXUIElement]) ?? []).isEmpty {
            resolved.activate()
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/open")
            proc.arguments = ["-a", cleanStr(resolved.localizedName ?? cleanTarget)]
            try? proc.run()
            proc.waitUntilExit()
            for _ in 0..<15 {
                usleep(120_000)
                var w2: CFTypeRef?
                AXUIElementCopyAttributeValue(appEl, kAXWindowsAttribute as CFString, &w2)
                if let win = (w2 as? [AXUIElement])?.first {
                    var kids: CFTypeRef?
                    AXUIElementCopyAttributeValue(win, kAXChildrenAttribute as CFString, &kids)
                    if ((kids as? [AXUIElement]) ?? []).count >= 3 {
                        break
                    }
                }
            }
        }
    }
    return resolved
}

private func scanWindow(
    _ app: NSRunningApplication,
    maxScan: Int,
    maxItems: Int
) -> (String, [[String: Any]], [(AXUIElement, String, String, (Int, Int, Int, Int)?)]) {
    let appEl = AXUIElementCreateApplication(app.processIdentifier)
    var winsRef: CFTypeRef?
    AXUIElementCopyAttributeValue(appEl, kAXWindowsAttribute as CFString, &winsRef)
    let wins = (winsRef as? [AXUIElement]) ?? []
    guard let win = wins.first else {
        return ("", [], [])
    }
    let winTitle = attrString(win, kAXTitleAttribute as CFString)
    var queue: [AXUIElement] = [win]
    var visited = 0
    var elementsJson: [[String: Any]] = []
    var rawNodes: [(AXUIElement, String, String, (Int, Int, Int, Int)?)] = []

    let skipRoles: Set<String> = ["AXGroup", "AXImage", "AXSplitGroup", "AXScrollBar", "AXToolbar"]
    let skipLabels: Set<String> = ["group", "image", "collection", "Nav bar", "scroll area"]

    while !queue.isEmpty && visited < maxScan {
        let cur = queue.removeFirst()
        visited += 1
        let role = attrString(cur, kAXRoleAttribute as CFString)
        let title = attrString(cur, kAXTitleAttribute as CFString)
        let desc = attrString(cur, kAXDescriptionAttribute as CFString)
        let val = attrString(cur, kAXValueAttribute as CFString)
        let label = [title, desc, val].first { !$0.isEmpty && !skipLabels.contains($0) } ?? ""
        let frame = attrFrame(cur)

        if !label.isEmpty && !skipRoles.contains(role) {
            let trimmed = String(label.prefix(500))
            rawNodes.append((cur, role, trimmed, frame))
            if elementsJson.count < maxItems {
                var item: [String: Any] = ["role": role, "label": trimmed]
                if let f = frame {
                    item["x"] = f.0
                    item["y"] = f.1
                    item["w"] = f.2
                    item["h"] = f.3
                }
                elementsJson.append(item)
            }
        }

        var kidsRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(cur, kAXChildrenAttribute as CFString, &kidsRef) == .success,
           let kids = kidsRef as? [AXUIElement]
        {
            queue.append(contentsOf: kids)
        }
    }
    return (winTitle, elementsJson, rawNodes)
}

private func printJson(_ obj: [String: Any]) {
    if let data = try? JSONSerialization.data(withJSONObject: obj, options: []),
       let text = String(data: data, encoding: .utf8)
    {
        print(text)
    }
}

private func argValue(_ flag: String) -> String {
    let args = CommandLine.arguments
    if let idx = args.firstIndex(of: flag), idx + 1 < args.count {
        return args[idx + 1]
    }
    return ""
}

let mode = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "inspect"
let appArg = argValue("--app")
let queryArg = cleanStr(argValue("--query"))
let maxScan = Int(argValue("--max-scan")) ?? 900
let maxItems = Int(argValue("--max-items")) ?? 80

let runningApps = NSWorkspace.shared.runningApplications
    .filter { $0.activationPolicy == .regular }
    .compactMap { cleanStr($0.localizedName ?? "") }
    .filter { !$0.isEmpty }
let frontmostName = cleanStr(NSWorkspace.shared.frontmostApplication?.localizedName ?? "")

guard let targetApp = ensureAppWindow(appArg) else {
    printJson([
        "ok": false,
        "error": "Target app not running or could not open window",
        "frontmost_app": frontmostName,
        "running_apps": runningApps,
        "elements": [],
    ])
    exit(1)
}

let targetName = cleanStr(targetApp.localizedName ?? appArg)

if mode == "inspect" {
    let (winTitle, elems, _) = scanWindow(targetApp, maxScan: maxScan, maxItems: maxItems)
    printJson([
        "ok": true,
        "frontmost_app": frontmostName.isEmpty ? targetName : frontmostName,
        "target_app": targetName,
        "frontmost_window": winTitle,
        "running_apps": runningApps,
        "elements": elems,
    ])
    exit(0)
}

if mode == "click" {
    targetApp.activate()
    usleep(180_000)
    let xArg = Int(argValue("--x"))
    let yArg = Int(argValue("--y"))
    if let px = xArg, let py = yArg {
        let pt = CGPoint(x: px, y: py)
        CGEvent(mouseEventSource: nil, mouseType: .leftMouseDown, mouseCursorPosition: pt, mouseButton: .left)?.post(tap: .cghidEventTap)
        usleep(40_000)
        CGEvent(mouseEventSource: nil, mouseType: .leftMouseUp, mouseCursorPosition: pt, mouseButton: .left)?.post(tap: .cghidEventTap)
        usleep(250_000)
        printJson(["ok": true, "clicked": "\(px),\(py)", "target_app": targetName])
        exit(0)
    }
    guard !queryArg.isEmpty else {
        printJson(["ok": false, "error": "Missing --query or --x/--y"])
        exit(1)
    }
    let (_, _, nodes) = scanWindow(targetApp, maxScan: max(maxScan, 1200), maxItems: 300)
    let qLow = queryArg.lowercased()
    let minY = Int(argValue("--min-y"))
    let maxY = Int(argValue("--max-y"))
    let maxX = Int(argValue("--max-x"))
    let interactiveRoles: Set<String> = ["AXButton", "AXRow", "AXCell", "AXLink", "AXMenuItem", "AXCheckBox", "AXRadioButton", "AXTabButton"]
    let scored = nodes.compactMap { node -> (Int, AXUIElement, String, (Int, Int, Int, Int)?)? in
        let lLow = node.2.lowercased()
        guard lLow.contains(qLow) else { return nil }
        if let f = node.3 {
            if let my = minY, f.1 < my { return nil }
            if let xy = maxY, f.1 > xy { return nil }
            if let mx = maxX, f.0 > mx { return nil }
        }
        var score = 1
        if lLow == qLow { score += 50 }
        else if lLow.hasPrefix(qLow) { score += 25 }
        if interactiveRoles.contains(node.1) { score += 10 }
        return (score, node.0, node.2, node.3)
    }.sorted { $0.0 > $1.0 }

    guard let best = scored.first else {
        printJson(["ok": false, "error": "UI element not found matching '\(queryArg)'", "target_app": targetName])
        exit(1)
    }
    let axRes = AXUIElementPerformAction(best.1, kAXPressAction as CFString)
    if axRes != .success, let f = best.3 {
        let pt = CGPoint(x: f.0, y: f.1)
        CGEvent(mouseEventSource: nil, mouseType: .leftMouseDown, mouseCursorPosition: pt, mouseButton: .left)?.post(tap: .cghidEventTap)
        usleep(40_000)
        CGEvent(mouseEventSource: nil, mouseType: .leftMouseUp, mouseCursorPosition: pt, mouseButton: .left)?.post(tap: .cghidEventTap)
    }
    usleep(350_000)
    printJson(["ok": true, "clicked": best.2, "target_app": targetName, "ax_status": axRes.rawValue])
    exit(0)
}

if mode == "scroll" {
    targetApp.activate()
    usleep(120_000)
    let dir = cleanStr(argValue("--direction")).lowercased()
    let amount = Int32(argValue("--amount")) ?? 6
    let delta: Int32 = (dir == "up") ? amount : -amount
    if let ev = CGEvent(scrollWheelEvent2Source: nil, units: .line, wheelCount: 1, wheel1: delta, wheel2: 0, wheel3: 0) {
        ev.post(tap: .cghidEventTap)
    }
    usleep(250_000)
    printJson(["ok": true, "scrolled": dir.isEmpty ? "down" : dir, "target_app": targetName])
    exit(0)
}

printJson(["ok": false, "error": "Unknown mode \(mode)"])
exit(1)
