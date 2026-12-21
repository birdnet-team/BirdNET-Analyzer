(function () {
  "use strict";

  var REPO = "birdnet-team/BirdNET-Analyzer";
  var API = "https://api.github.com/repos/" + REPO + "/releases/";
  var RELEASES = "https://github.com/" + REPO + "/releases/";
  var VERSION = /^[0-9]+(\.[0-9]+)*(-[A-Za-z0-9.]+)?$/;
  var SYSTEMS = ["windows", "macos", "linux"];
  var FILES = ["windows", "macos", "appimage", "deb"];
  var STORE = "bn-download:";
  var HOUR = 60 * 60 * 1000;
  // An answer that lacks a file, a size or a sum, or is for another version, is asked for again
  // after five minutes.
  var RECHECK = 5 * 60 * 1000;
  // The Linux packages of 3.0.0 were attached 30 minutes after the release was published.
  var LINUX_LATE = 2 * HOUR;
  var TIMEOUT = 10 * 1000;
  var root = document.documentElement;
  var tabs = [];
  var panels = [];

  // Answers and a rate limit are shared by all tabs; the chosen system stays with its tab.
  function stored(area, key) {
    try {
      return window[area].getItem(STORE + key);
    } catch (error) {
      return null;
    }
  }

  function store(area, key, value) {
    try {
      window[area].setItem(STORE + key, value);
    } catch (error) {}
  }

  function detect() {
    var data = navigator.userAgentData;
    var agent = navigator.userAgent || "";
    var platform = navigator.platform || "";
    var named = (data && data.platform) || platform || agent;
    var all = named + " " + platform + " " + agent;

    // An iPad reports itself as a Mac, an Android device as Linux.
    if ((data && data.mobile) || /Android|iPhone|iPad|iPod/i.test(all) || (/Mac/i.test(platform) && navigator.maxTouchPoints > 1)) {
      return { handheld: true };
    }
    if (/CrOS|Chrome ?OS|Chromium ?OS/i.test(all)) return {};
    if (/Win/i.test(named)) return { system: "windows" };
    if (/Mac/i.test(named)) return { system: "macos" };
    // Chromium names the processor in navigator.platform only.
    if (/Linux/i.test(named)) return { system: "linux", arm: /arm|aarch/i.test(platform) };
    return {};
  }

  function systemInAddress() {
    var id = location.hash.slice(1);
    return SYSTEMS.indexOf(id) >= 0 ? id : null;
  }

  function chosenBefore() {
    var id = stored("sessionStorage", "system");
    return SYSTEMS.indexOf(id) >= 0 ? id : null;
  }

  function write(element, values, from) {
    var text = element.getAttribute(from || "data-bn-text") || "";
    Object.keys(values || {}).forEach(function (key) {
      text = text.split("{" + key + "}").join(values[key]);
    });
    element.textContent = text;
  }

  function show(system) {
    root.setAttribute("data-bn-dl", system);
    tabs.forEach(function (tab, index) {
      var selected = panels[index].id === system;
      panels[index].setAttribute("role", "tabpanel");
      panels[index].setAttribute("aria-labelledby", tab.id);
      tab.setAttribute("aria-selected", selected ? "true" : "false");
      tab.tabIndex = selected ? 0 : -1;
    });
  }

  function choose(system) {
    show(system);
    try {
      // An address that names a system would bring that one back on a reload.
      if (systemInAddress()) history.replaceState(null, "", "#" + system);
    } catch (error) {}
    store("sessionStorage", "system", system);
  }

  function setupTabs() {
    var list = document.querySelector(".bn-dl-tabs");
    tabs = list ? Array.prototype.slice.call(list.querySelectorAll("[role='tab']")) : [];
    panels = tabs.map(function (tab) {
      return document.getElementById(tab.getAttribute("aria-controls"));
    });
    if (!tabs.length || panels.indexOf(null) >= 0) throw new Error("download.js: no tabs");

    tabs.forEach(function (tab, index) {
      tab.addEventListener("click", function () {
        choose(panels[index].id);
      });
    });

    list.addEventListener("keydown", function (event) {
      var index = tabs.indexOf(document.activeElement);
      var last = tabs.length - 1;
      var target = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: last }[event.key];
      if (index < 0 || target === undefined || event.altKey || event.ctrlKey || event.metaKey) return;
      event.preventDefault();
      target = target > last ? 0 : target < 0 ? last : target;
      choose(panels[target].id);
      tabs[target].focus();
    });

    window.addEventListener("hashchange", function () {
      var system = systemInAddress();
      if (!system) return;
      choose(system);
      document.getElementById(system).scrollIntoView();
    });

    if (root.hasAttribute("data-bn-dl")) show(root.getAttribute("data-bn-dl"));
  }

  function markVisitor() {
    var os = root.getAttribute("data-bn-dl-os");
    if (SYSTEMS.indexOf(os) < 0) return;
    document.querySelectorAll("tr[data-bn-os='" + os + "'] .bn-dl-yours").forEach(function (mark) {
      write(mark);
    });
  }

  function settle(state) {
    if (!root.hasAttribute("data-bn-dl-api")) return;
    var area = document.querySelector(".bn-dl-sums-area");
    // Without sums the checksum table goes, which moves what follows it: only while all of
    // that is still out of sight below. Otherwise its room stays.
    if (state === "fail" && area && area.getBoundingClientRect().top < window.innerHeight) {
      area.classList.add("bn-dl-held");
    }
    root.setAttribute("data-bn-dl-api", state);
  }

  function withVersion(text, built, version) {
    var pattern = new RegExp("(^|[^0-9.])" + built.replace(/\./g, "\\.") + "(?![0-9.]*[0-9])", "g");
    return text.replace(pattern, "$1" + version);
  }

  function builtNames() {
    var names = {};
    var found = FILES.every(function (key) {
      var link = document.querySelector(".bn-dl-get[data-bn-file='" + key + "'] > a[href]");
      var href = link ? link.getAttribute("href") : "";
      if (href.indexOf(RELEASES + "download/") !== 0) return false;
      names[key] = decodeURIComponent(href.split("/").pop());
      return true;
    });
    return found ? names : null;
  }

  function size(value) {
    return typeof value === "number" && value > 0 && value % 1 === 0;
  }

  function understood(data, built, names) {
    if (!data || typeof data.tag_name !== "string" || !Array.isArray(data.assets)) return null;
    var tag = data.tag_name;
    var version = tag.slice(1);
    if (tag.charAt(0) !== "v" || !VERSION.test(version)) return null;

    var base = RELEASES + "download/" + tag + "/";
    var wanted = {};
    FILES.forEach(function (key) {
      wanted[withVersion(names[key], built, version)] = key;
    });

    var files = {};
    var sound = data.assets.every(function (asset) {
      var name = asset && asset.name;
      var url = asset && asset.browser_download_url;
      if (typeof name !== "string" || typeof url !== "string" || url.indexOf(base) !== 0) return false;
      if (!Object.prototype.hasOwnProperty.call(wanted, name)) return true;
      if (url !== base + name) return false;
      if (asset.state === "uploaded") {
        files[wanted[name]] = {
          size: size(asset.size) ? asset.size : null,
          sha: /^sha256:[0-9a-f]{64}$/.test(asset.digest) ? asset.digest.slice(7) : null
        };
      }
      return true;
    });
    if (!sound) return null;

    return {
      version: version,
      published: typeof data.published_at === "string" ? data.published_at : null,
      files: files
    };
  }

  function sound(release) {
    var files = release && release.files;
    return (
      !!files &&
      typeof files === "object" &&
      typeof release.version === "string" &&
      VERSION.test(release.version) &&
      (release.published === null || typeof release.published === "string") &&
      Object.keys(files).every(function (key) {
        var file = files[key];
        return (
          FILES.indexOf(key) >= 0 &&
          !!file &&
          (file.size === null || size(file.size)) &&
          (file.sha === null || /^[0-9a-f]{64}$/.test(file.sha))
        );
      })
    );
  }

  function kept(built) {
    try {
      var entry = JSON.parse(stored("localStorage", "v" + built));
      var age = Date.now() - entry.at;
      var release = entry.release;
      if (
        age >= 0 &&
        age < (entry.complete === true ? HOUR : RECHECK) &&
        sound(release) &&
        (release.version === built || entry.latest === true)
      ) {
        return release;
      }
    } catch (error) {}
    return null;
  }

  function keep(built, release, complete, latest) {
    store("localStorage", "v" + built, JSON.stringify({ at: Date.now(), complete: complete, latest: latest, release: release }));
  }

  function backOff(response) {
    var now = Date.now();
    var reset = Number(response.headers.get("x-ratelimit-reset")) * 1000;
    var retry = Number(response.headers.get("retry-after")) * 1000;
    var until = reset > now ? reset : retry > 0 ? now + retry : now + RECHECK;
    store("localStorage", "limited", String(Math.min(until, now + HOUR)));
  }

  function limited() {
    var until = Number(stored("localStorage", "limited"));
    var now = Date.now();
    return until > now && until <= now + HOUR;
  }

  function ask(path) {
    var options = { headers: { Accept: "application/vnd.github+json" } };
    if (window.AbortController) {
      var control = new AbortController();
      options.signal = control.signal;
      setTimeout(function () {
        control.abort();
      }, TIMEOUT);
    }
    return fetch(API + path, options).then(function (response) {
      var answer = { path: path, status: response.status };
      if (response.status === 403 || response.status === 429) backOff(response);
      if (!response.ok) return answer;
      return response.json().then(
        function (data) {
          answer.data = data;
          return answer;
        },
        function () {
          return answer;
        }
      );
    });
  }

  function places(key) {
    return Array.prototype.slice.call(document.querySelectorAll("[data-bn-file='" + key + "']"));
  }

  function turn(swap, on) {
    Array.prototype.forEach.call(swap.children, function (child) {
      child.classList.toggle("bn-dl-on", child === on);
    });
  }

  function megabytes(bytes) {
    var count = Math.round(bytes / 1e6);
    return count < 1000 ? count + " MB" : (bytes / 1e9).toFixed(2) + " GB";
  }

  function group(holder, sum) {
    holder.textContent = "";
    for (var at = 0; at < sum.length; at += 8) {
      var part = document.createElement("span");
      part.textContent = sum.slice(at, at + 8);
      holder.appendChild(part);
      holder.appendChild(document.createElement("wbr"));
    }
  }

  function fill(key, file) {
    var shown = file.size ? megabytes(file.size) : "";

    places(key).forEach(function (place) {
      if (place.classList.contains("bn-dl-size")) {
        if (!shown) return;
        var known = place.querySelector(".bn-dl-known");
        write(known, { size: shown });
        turn(place, known);
      } else if (place.closest(".bn-dl-files")) {
        place.querySelector(".bn-dl-col-size .bn-dl-mb").textContent = shown;
      } else if (place.closest(".bn-dl-sums")) {
        if (file.size) write(place.querySelector(".bn-dl-bytes"), { bytes: file.size.toLocaleString("en-US") });
        if (file.sha) group(place.querySelector(".bn-dl-sum"), file.sha);
      }
    });
  }

  function hold(key, page, early) {
    places(key).forEach(function (place) {
      place.classList.add("bn-dl-absent");
      if (place.classList.contains("bn-dl-get")) {
        var why = place.querySelector(".bn-dl-why");
        var reason = why.children[early ? 0 : why.children.length - 1];
        place.querySelector(".bn-dl-btn").removeAttribute("href");
        write(place.querySelector(".bn-dl-missing .bn-dl-label"));
        write(reason);
        turn(why, reason);
      } else if (place.classList.contains("bn-dl-size")) {
        var link = place.querySelector(".bn-dl-wait");
        write(link);
        link.setAttribute("href", page);
        turn(place, link);
      } else if (place.closest(".bn-dl-files")) {
        place.querySelector(".bn-dl-link").removeAttribute("href");
        write(place.querySelector(".bn-dl-not"));
      } else if (place.closest(".bn-dl-sums")) {
        write(place.querySelector(".bn-dl-bytes"), null, "data-bn-missing");
      }
    });
  }

  function renameAll(built, version) {
    var article = document.querySelector(".bn-article");
    var walker = document.createTreeWalker(article, NodeFilter.SHOW_TEXT);
    var node;

    // The lead keeps the version of these docs: another version could wrap it differently, above the control.
    while ((node = walker.nextNode())) {
      if (node.nodeValue.indexOf(built) >= 0 && !node.parentNode.closest(".bn-dl-lead")) {
        node.nodeValue = withVersion(node.nodeValue, built, version);
      }
    }
    article.querySelectorAll("a[href^='" + RELEASES + "']").forEach(function (link) {
      link.setAttribute("href", withVersion(link.getAttribute("href"), built, version));
    });
  }

  function day(published) {
    try {
      var date = new Date(published);
      if (published && !isNaN(date)) {
        return date.toLocaleDateString("en-US", { year: "numeric", month: "long", day: "numeric", timeZone: "UTC" });
      }
    } catch (error) {}
    return "";
  }

  function present(release, built) {
    var other = release.version !== built;
    var page = RELEASES + "tag/v" + release.version;
    var age = Date.now() - Date.parse(release.published);
    var early = age >= 0 && age < LINUX_LATE;
    var missing = [];

    if (other) renameAll(built, release.version);
    FILES.forEach(function (key) {
      if (release.files[key]) {
        fill(key, release.files[key]);
      } else {
        missing.push(key);
        hold(key, page, early);
      }
    });

    var band = document.querySelector(".bn-dl-status");
    var date = day(release.published);
    if (band && other) {
      var older = band.querySelector(".bn-dl-older");
      // A version is narrower than {latest}: an empty copy keeps the room.
      band.appendChild(older.cloneNode(false));
      write(older, { latest: release.version });
      turn(band, older);
    } else if (band && date) {
      var released = band.querySelector(".bn-dl-released");
      write(released, { date: date });
      turn(band, released);
    }

    var foot = document.querySelector(".bn-dl-foot");
    if (foot && missing.length) {
      var linux = missing.every(function (key) {
        return key === "appimage" || key === "deb";
      });
      var later = foot.querySelectorAll(".bn-dl-later")[linux && early ? 0 : 1];
      var link = later.querySelector(".bn-dl-page");
      write(later.firstElementChild);
      write(link);
      link.setAttribute("href", page);
      turn(foot, later);
    }

    root.setAttribute("data-bn-dl-api", "ok");
    return (
      !other &&
      FILES.every(function (key) {
        var file = release.files[key];
        return file && file.size && file.sha;
      })
    );
  }

  function loadRelease() {
    // Without the room reserved before the first paint, any answer would move the page.
    if (root.getAttribute("data-bn-dl-api") !== "wait") return;
    var marker = document.querySelector("[data-bn-download]");
    var built = marker ? marker.getAttribute("data-bn-download") : "";
    var names = builtNames();
    if (!VERSION.test(built) || !names) return settle("fail");

    var release = kept(built);
    if (release) {
      present(release, built);
      return;
    }

    ask("tags/v" + built)
      .then(function (answer) {
        return answer.status === 404 ? ask("latest") : answer;
      })
      .then(function (answer) {
        var found = answer.data ? understood(answer.data, built, names) : null;
        var latest = answer.path === "latest";
        if (found && (found.version === built || latest)) {
          keep(built, found, present(found, built), latest);
        } else {
          settle("fail");
        }
      })
      .catch(function () {
        settle("fail");
      });
  }

  function init() {
    try {
      setupTabs();
    } catch (error) {
      root.removeAttribute("data-bn-dl");
    }
    try {
      markVisitor();
    } catch (error) {}
    try {
      loadRelease();
    } catch (error) {
      settle("fail");
    }
  }

  var device = detect();
  var shown = systemInAddress() || chosenBefore() || device.system;
  if (shown) root.setAttribute("data-bn-dl", shown);
  if (device.system) root.setAttribute("data-bn-dl-os", device.arm ? "linux-arm" : device.system);
  if (device.handheld) root.setAttribute("data-bn-dl-device", "handheld");
  if (window.fetch && !limited()) root.setAttribute("data-bn-dl-api", "wait");

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
