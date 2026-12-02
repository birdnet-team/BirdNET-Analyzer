(function () {
  "use strict";

  function setupDrawer() {
    var toggle = document.querySelector(".bn-nav-toggle");
    var scrim = document.querySelector(".bn-scrim");
    if (!toggle || !scrim) return;
    var body = document.body;

    function set(open) {
      body.classList.toggle("bn-nav-open", open);
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
      toggle.setAttribute("aria-label", open ? "Close the navigation" : "Open the navigation");
      toggle.querySelector("use").setAttribute("href", open ? "#bi-x-lg" : "#bi-list");
      scrim.hidden = !open;
    }

    toggle.addEventListener("click", function () {
      set(!body.classList.contains("bn-nav-open"));
    });
    scrim.addEventListener("click", function () {
      set(false);
    });
    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && body.classList.contains("bn-nav-open")) {
        set(false);
        toggle.focus();
      }
    });
    window.matchMedia("(min-width: 1100px)").addEventListener("change", function (mq) {
      if (mq.matches) set(false);
    });
  }

  function setupCopyButtons() {
    document.querySelectorAll("div.highlight").forEach(function (block) {
      var pre = block.querySelector("pre");
      if (!pre || !navigator.clipboard) return;
      var button = document.createElement("button");
      button.type = "button";
      button.className = "bn-copy";
      button.setAttribute("aria-label", "Copy to clipboard");
      button.innerHTML = '<svg class="bn-icon" aria-hidden="true"><use href="#bi-clipboard"/></svg>';
      button.addEventListener("click", function () {
        navigator.clipboard.writeText(pre.innerText.replace(/\n$/, "")).then(function () {
          button.classList.add("bn-copied");
          button.querySelector("use").setAttribute("href", "#bi-check2");
          setTimeout(function () {
            button.classList.remove("bn-copied");
            button.querySelector("use").setAttribute("href", "#bi-clipboard");
          }, 1500);
        });
      });
      block.appendChild(button);
    });
  }

  function wrapTables() {
    document.querySelectorAll(".bn-article table.docutils").forEach(function (table) {
      if (table.parentElement.classList.contains("bn-table-wrap")) return;
      var wrap = document.createElement("div");
      wrap.className = "bn-table-wrap";
      table.parentNode.insertBefore(wrap, table);
      wrap.appendChild(table);
    });
  }

  function setupScrollSpy() {
    var links = Array.prototype.slice.call(document.querySelectorAll(".bn-toc a[href^='#']"));
    if (!links.length || !("IntersectionObserver" in window)) return;
    var byId = {};
    var targets = [];
    links.forEach(function (link) {
      var id = decodeURIComponent(link.getAttribute("href").slice(1));
      var target = id && document.getElementById(id);
      if (target) {
        byId[id] = link;
        targets.push(target);
      }
    });
    var visible = {};

    function mark() {
      var current = null;
      targets.forEach(function (target) {
        if (visible[target.id]) current = target.id;
      });
      if (!current) return;
      links.forEach(function (link) {
        link.classList.toggle("bn-current", link === byId[current]);
      });
    }

    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          visible[entry.target.id] = entry.isIntersecting;
        });
        mark();
      },
      { rootMargin: "-64px 0px -60% 0px" }
    );
    targets.forEach(function (target) {
      observer.observe(target);
    });
  }

  function fillSearchFields() {
    var query = new URLSearchParams(location.search).get("q");
    if (!query) return;
    document.querySelectorAll(".bn-search input, .bn-drawer-search input").forEach(function (input) {
      input.value = query;
    });
  }

  function init() {
    setupDrawer();
    setupCopyButtons();
    wrapTables();
    setupScrollSpy();
    fillSearchFields();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
