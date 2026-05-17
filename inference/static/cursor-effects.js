/**
 * Minimal following-dot cursor helper used by inference/app.py.
 */
(function (global) {
  function followingDotCursor(options) {
    var color = (options && options.color) || "#1a73e8";
    var dot = document.createElement("div");
    dot.style.cssText =
      "position:fixed;width:12px;height:12px;border-radius:50%;pointer-events:none;" +
      "z-index:99999;transform:translate(-50%,-50%);background:" +
      color +
      ";opacity:0.6;";
    document.body.appendChild(dot);
    document.addEventListener("mousemove", function (e) {
      dot.style.left = e.clientX + "px";
      dot.style.top = e.clientY + "px";
    });
  }

  global.cursoreffects = global.cursoreffects || {};
  global.cursoreffects.followingDotCursor = followingDotCursor;
})(typeof window !== "undefined" ? window : this);
