
/* ==========================================================================
   RepoNexus — Frontend Controller
   Live Flask Backend + PostgreSQL + pgvector RAG + Separate Demo Mode

   API endpoints:
     - POST   /api/analyze
     - POST   /api/chat
     - GET    /api/history
     - DELETE /api/history
     - GET    /api/config/status

   Vanilla JavaScript only.
   ========================================================================== */

(function () {
  "use strict";

  // ------------------------------------------------------------------------
  // 1. Configuration & Sample Demo Data
  // ------------------------------------------------------------------------

  const isLocalHost =
    window.location.hostname === "127.0.0.1" ||
    window.location.hostname === "localhost";

  const API_BASE_URL =
    window.location.protocol === "file:" ||
    (isLocalHost && window.location.port && window.location.port !== "5000")
      ? "http://127.0.0.1:5000"
      : "";

  const SECTION_TITLES = {
    dashboard: "Dashboard",
    analysis: "Repository Analysis",
    explorer: "Code Explorer",
    history: "Chat History",
    settings: "Settings"
  };

  const LANGUAGE_DOT_CLASS = {
    Python: "lang-dot--python",
    C: "lang-dot--c",
    "C++": "lang-dot--cpp",
    Java: "lang-dot--java",
    JavaScript: "lang-dot--js"
  };

  const DEMO_FILES = [
    {
      path: "backend/app.py",
      language: "Python",
      content_preview: [
        "from flask import Flask, jsonify",
        "",
        "app = Flask(__name__)",
        "",
        "@app.route(\"/\")",
        "def home():",
        "    return jsonify({",
        "        \"project\": \"RepoNexus\",",
        "        \"message\": \"Welcome to RepoNexus!\",",
        "        \"status\": \"Running\"",
        "    })"
      ].join("\n")
    },
    {
      path: "core/analyzer.py (Sample)",
      language: "Python",
      content_preview: [
        "# SAMPLE PREVIEW FILE — Demo Mode placeholder",
        "SUPPORTED_LANGUAGES = [\"Python\", \"C\", \"C++\", \"Java\", \"JavaScript\"]",
        "",
        "def inspect_repository_preview(repo_slug: str) -> dict:",
        "    return {\"repository\": repo_slug, \"status\": \"demo_preview\"}"
      ].join("\n")
    },
    {
      path: "frontend/script.js (Sample)",
      language: "JavaScript",
      content_preview: [
        "// Demo Mode preview snippet",
        "// Submit any public GitHub URL above to inspect real repository files."
      ].join("\n")
    }
  ];

  const DEMO_TREE_TEXT = [
    "reponexus-demo/  # Sample placeholder structure",
    "├── backend/",
    "│   ├── app.py",
    "│   └── routes.py",
    "├── core/",
    "│   ├── analyzer.py",
    "│   └── chunker.py",
    "├── frontend/",
    "│   └── index.html",
    "└── README.md"
  ].join("\n");

  const DEMO_QA_MAP = {
    "explain this project":
      "Demo Mode: RepoNexus is an AI-powered GitHub Repository Understanding and Code Intelligence platform. Submit a public GitHub URL to inspect repository architecture, Tree-sitter AST symbols, and PostgreSQL + pgvector RAG Q&A.",

    "where is authentication implemented?":
      "Demo Mode: Authentication is not implemented in the sample preview. Submit a repository URL above to query real files in that codebase.",

    "explain the backend architecture":
      "RepoNexus uses a modular Flask backend (backend/app.py, backend/routes/, and backend/services/) combining GitHub REST ingestion, Tree-sitter AST parsing, Sentence-Transformers embeddings, PostgreSQL with pgvector, LangChain, and Google Gemini.",

    "which files handle database operations?":
      "In RepoNexus itself, backend/services/database_service.py manages PostgreSQL persistence for repository metadata and chat history, while backend/services/rag_service.py manages code-vector storage and semantic retrieval using pgvector."
  };

  const state = {
    mode: "demo",
    activeSection: "dashboard",
    currentRepoSlug: "acme/reponexus-demo",
    sessionId: null,
    isAnalyzing: false,
    isChatResponding: false,
    liveAnalysis: null,
    files: DEMO_FILES.slice(),
    activeFilePath: DEMO_FILES[0].path,
    messages: [],
    persistedHistory: []
  };

  // ------------------------------------------------------------------------
  // 2. DOM References
  // ------------------------------------------------------------------------

  const appShell = document.getElementById("app-shell");
  const sidebarBackdrop = document.getElementById("sidebar-backdrop");
  const sidebarCollapseBtn = document.getElementById("sidebar-collapse-btn");
  const mobileMenuBtn = document.getElementById("mobile-menu-btn");
  const navIndicator = document.getElementById("nav-active-indicator");

  const navItems = Array.from(
    document.querySelectorAll(".nav-item[data-section]")
  );

  const viewSections = Array.from(
    document.querySelectorAll(".view-section")
  );

  const topbarTitle = document.getElementById("topbar-section-title");
  const topbarEnvBadge = document.getElementById("topbar-env-badge");
  const topbarRepoName = document.getElementById("topbar-repo-name");
  const sidebarModeTitle = document.getElementById("sidebar-mode-title");
  const sidebarModeSubtitle = document.getElementById("sidebar-mode-subtitle");

  // URL Form & Overview
  const analyzeForm = document.getElementById("repo-analyze-form");
  const repoInputWrapper = document.getElementById("repo-input-wrapper");
  const repoUrlInput = document.getElementById("repo-url-input");
  const clearUrlBtn = document.getElementById("clear-url-btn");
  const analyzeBtn = document.getElementById("analyze-repo-btn");
  const repoFeedback = document.getElementById("repo-url-feedback");

  const presetChips = Array.from(
    document.querySelectorAll(".preset-chip[data-sample-url]")
  );

  const resetDemoBtn = document.getElementById("reset-demo-btn");

  const overviewSubtitle = document.getElementById("overview-subtitle");
  const overviewDataBadge = document.getElementById("overview-data-badge");
  const overviewDataBadgeText = document.getElementById("overview-data-badge-text");
  const overviewGrid = document.getElementById("overview-grid");

  const ovChipRepo = document.getElementById("ov-chip-repo");
  const ovChipLang = document.getElementById("ov-chip-lang");
  const ovChipFiles = document.getElementById("ov-chip-files");
  const ovChipStatus = document.getElementById("ov-chip-status");

  const ovRepoName = document.getElementById("ov-repo-name");
  const ovRepoNote = document.getElementById("ov-repo-note");
  const ovLanguage = document.getElementById("ov-language");
  const ovLanguageNote = document.getElementById("ov-language-note");
  const ovFileCount = document.getElementById("ov-file-count");
  const ovFileNote = document.getElementById("ov-file-note");
  const ovStatusWrap = document.getElementById("ov-status-wrap");
  const ovStatusText = document.getElementById("ov-status-text");
  const ovStatusNote = document.getElementById("ov-status-note");
  const ovTreeLabel = document.getElementById("ov-tree-label");
  const ovStructureTree = document.getElementById("ov-structure-tree");

  // Chat
  const chatModeBannerText = document.getElementById("chat-mode-banner-text");
  const chatMessagesEl = document.getElementById("chat-messages");
  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");
  const chatSendBtn = document.getElementById("chat-send-btn");
  const clearChatBtn = document.getElementById("clear-chat-btn");
  const chatContextLabel = document.getElementById("chat-context-label");
  const chatDisclaimerText = document.getElementById("chat-disclaimer-text");

  const suggestionChips = Array.from(
    document.querySelectorAll(".suggestion-chip[data-question]")
  );

  // Analysis Section
  const analysisModeBadge = document.getElementById("analysis-mode-badge");
  const analysisLangNote = document.getElementById("analysis-lang-note");
  const analysisLangBars = document.getElementById("analysis-lang-bars");
  const analysisArchOverview = document.getElementById("analysis-arch-overview");
  const analysisEntryPoints = document.getElementById("analysis-entry-points");
  const analysisSymbolsNote = document.getElementById("analysis-symbols-note");
  const analysisSymbolsList = document.getElementById("analysis-symbols-list");

  // Explorer & History
  const explorerModeBadge = document.getElementById("explorer-mode-badge");
  const explorerDesc = document.getElementById("explorer-desc");
  const explorerTreeHeader = document.getElementById("explorer-tree-header");
  const explorerFileList = document.getElementById("explorer-file-list");
  const explorerActivePath = document.getElementById("explorer-active-path");
  const explorerActiveLang = document.getElementById("explorer-active-lang");
  const explorerCodeContent = document.getElementById("explorer-code-content");
  const askAboutFileBtn = document.getElementById("ask-about-file-btn");

  const historyListEl = document.getElementById("history-list");
  const historyCountBadge = document.getElementById("history-count-badge");
  const clearPersistedHistoryBtn = document.getElementById(
    "clear-persisted-history-btn"
  );

  // Settings
  const settingCompactSidebar = document.getElementById("setting-compact-sidebar");
  const settingReducedMotion = document.getElementById("setting-reduced-motion");
  const settingStackStatusText = document.getElementById(
    "setting-stack-status-text"
  );
  const settingStackBadge = document.getElementById("setting-stack-badge");

  const settingGithubToken = document.getElementById("setting-github-token");
  const settingLlmBaseUrl = document.getElementById("setting-llm-base-url");
  const settingLlmModel = document.getElementById("setting-llm-model");
  const settingLlmApiKey = document.getElementById("setting-llm-api-key");
  const settingGithubTokenStatus = document.getElementById("setting-github-token-status");
  const settingLlmKeyStatus = document.getElementById("setting-llm-key-status");
  const settingEnvNote = document.getElementById("setting-env-note");

  const saveApiSettingsBtn = document.getElementById("save-api-settings-btn");
  const apiSettingsFeedback = document.getElementById("api-settings-feedback");

  // ------------------------------------------------------------------------
  // 3. Utility Helpers
  // ------------------------------------------------------------------------

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = String(text);
    return div.innerHTML;
  }

  function formatInlineCode(text) {
    return escapeHtml(text).replace(/`([^`]+)`/g, "<code>$1</code>");
  }

  function getTimeStamp() {
    return new Date().toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit"
    });
  }

  function validateGitHubUrl(rawValue) {
    const trimmed = rawValue.trim();

    if (!trimmed) {
      return {
        valid: false,
        error: "Please enter a GitHub repository URL (e.g., https://github.com/pallets/flask)."
      };
    }

    let parsed;

    try {
      parsed = new URL(trimmed);
    } catch (_err) {
      return {
        valid: false,
        error: "Invalid URL format. Include https://github.com/owner/repository."
      };
    }

    if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
      return {
        valid: false,
        error: "URL must start with https:// or http://."
      };
    }

    const host = parsed.hostname.toLowerCase();

    if (host !== "github.com" && host !== "www.github.com") {
      return {
        valid: false,
        error: "Only github.com repository URLs are supported."
      };
    }

    const segments = parsed.pathname.split("/").filter(Boolean);

    if (segments.length < 2) {
      return {
        valid: false,
        error: "Incomplete GitHub path. Provide both owner and repository name."
      };
    }

    if (segments.length > 2) {
      return {
        valid: false,
        error: "Please enter the root repository URL (https://github.com/owner/repository)."
      };
    }

    const owner = segments[0];
    const repo = segments[1].replace(/\.git$/i, "");
    const validSegmentPattern = /^[A-Za-z0-9_.-]+$/;

    if (
      !validSegmentPattern.test(owner) ||
      !validSegmentPattern.test(repo)
    ) {
      return {
        valid: false,
        error: "Repository owner or name contains unsupported characters."
      };
    }

    return {
      valid: true,
      owner,
      repo,
      slug: `${owner}/${repo}`,
      normalizedUrl: `https://github.com/${owner}/${repo}`
    };
  }

  // ------------------------------------------------------------------------
  // 4. Navigation & Responsive Sidebar
  // ------------------------------------------------------------------------

  function positionNavIndicator() {
    const activeBtn = navItems.find(
      (btn) => btn.dataset.section === state.activeSection
    );

    if (!activeBtn || !navIndicator) return;

    navIndicator.style.opacity = "1";
    navIndicator.style.height = `${activeBtn.offsetHeight}px`;
    navIndicator.style.transform =
      `translateY(${activeBtn.offsetTop - 18}px)`;
  }

  function switchSection(sectionId) {
    if (!SECTION_TITLES[sectionId]) return;

    state.activeSection = sectionId;

    navItems.forEach((btn) => {
      const isMatch = btn.dataset.section === sectionId;

      btn.classList.toggle("is-active", isMatch);

      if (isMatch) {
        btn.setAttribute("aria-current", "page");
      } else {
        btn.removeAttribute("aria-current");
      }
    });

    viewSections.forEach((sec) => {
      const isMatch = sec.id === `section-${sectionId}`;
      sec.hidden = !isMatch;
      sec.classList.toggle("is-active", isMatch);
    });

    if (topbarTitle) {
      topbarTitle.textContent = SECTION_TITLES[sectionId];
    }

    positionNavIndicator();
    closeMobileSidebar();

    if (sectionId === "history") {
      fetchPersistedHistory();
    } else if (sectionId === "settings") {
      fetchBackendConfigStatus();
      fetchBackendSettings();
    }
  }

  function toggleDesktopSidebar(forceCollapsed) {
    if (!appShell) return;

    const nextState =
      typeof forceCollapsed === "boolean"
        ? forceCollapsed
        : !appShell.classList.contains("is-sidebar-collapsed");

    appShell.classList.toggle("is-sidebar-collapsed", nextState);

    if (sidebarCollapseBtn) {
      sidebarCollapseBtn.setAttribute("aria-expanded", String(!nextState));
      sidebarCollapseBtn.setAttribute(
        "aria-label",
        nextState ? "Expand sidebar" : "Collapse sidebar"
      );
    }

    if (settingCompactSidebar) {
      settingCompactSidebar.checked = nextState;
    }

    window.setTimeout(positionNavIndicator, 220);
  }

  function openMobileSidebar() {
    if (!appShell || !sidebarBackdrop || !mobileMenuBtn) return;

    appShell.classList.add("is-mobile-sidebar-open");
    sidebarBackdrop.classList.add("is-visible");
    mobileMenuBtn.setAttribute("aria-expanded", "true");
  }

  function closeMobileSidebar() {
    if (!appShell || !sidebarBackdrop || !mobileMenuBtn) return;

    appShell.classList.remove("is-mobile-sidebar-open");
    sidebarBackdrop.classList.remove("is-visible");
    mobileMenuBtn.setAttribute("aria-expanded", "false");
  }

  // ------------------------------------------------------------------------
  // 5. Live Backend Integration & Demo Mode Switching
  // ------------------------------------------------------------------------

  function setUrlFeedback(message, type) {
    if (repoFeedback) {
      repoFeedback.textContent = message;
      repoFeedback.classList.remove("is-error", "is-success");

      if (type === "error") {
        repoFeedback.classList.add("is-error");
      } else if (type === "success") {
        repoFeedback.classList.add("is-success");
      }
    }

    if (repoInputWrapper) {
      repoInputWrapper.classList.toggle("is-invalid", type === "error");
    }
  }

  function setSourceBadges(isLive) {
    const labelText = isLive ? "Live Data" : "Sample";

    [ovChipRepo, ovChipLang, ovChipFiles].forEach((el) => {
      if (!el) return;

      el.textContent = labelText;
      el.classList.toggle("is-live", isLive);
    });

    if (ovChipStatus) {
      ovChipStatus.textContent = isLive ? "RAG Ready" : "Demo";
      ovChipStatus.classList.toggle("is-live", isLive);
    }

    if (overviewDataBadge) {
      overviewDataBadge.classList.toggle("is-live", isLive);
    }

    if (overviewDataBadgeText) {
      overviewDataBadgeText.textContent = isLive
        ? "Live GitHub + Tree-sitter AST + PostgreSQL + pgvector"
        : "Clearly Labelled Sample Data";
    }

    if (overviewSubtitle) {
      overviewSubtitle.textContent = isLive
        ? "Actual repository metadata, supported languages, AST symbols, and PostgreSQL vector index stats."
        : "Placeholder preview cards illustrating repository metadata and structure.";
    }

    if (topbarEnvBadge) {
      topbarEnvBadge.textContent = isLive ? "Live Analysis" : "Demo Mode";
    }

    if (sidebarModeTitle) {
      sidebarModeTitle.textContent = isLive
        ? "Live RAG Mode"
        : "Demo UI Mode";
    }

    if (sidebarModeSubtitle) {
      sidebarModeSubtitle.textContent = isLive
        ? "AST + PostgreSQL + pgvector Active"
        : "Sample Data Loaded";
    }

    if (analysisModeBadge) {
      analysisModeBadge.classList.toggle("is-live", isLive);
      analysisModeBadge.textContent = isLive
        ? "Live AST Breakdown • Real Repository Metrics"
        : "Sample Preview • No Live Metrics";
    }

    if (explorerModeBadge) {
      explorerModeBadge.classList.toggle("is-live", isLive);
      explorerModeBadge.textContent = isLive
        ? "Live Indexed Source Files"
        : "Sample File Tree • Static Preview";
    }
  }

  function renderLanguageBreakdown(breakdown, isLive) {
    if (!analysisLangBars) return;

    analysisLangBars.innerHTML = "";

    const fillClasses = [
      "progress-fill--emerald",
      "progress-fill--sage",
      "progress-fill--muted",
      "progress-fill--dim"
    ];

    if (!breakdown || breakdown.length === 0) {
      analysisLangBars.innerHTML =
        "<p class=\"subpanel__note\">No supported source files (Python, C, C++, Java, JavaScript) detected in this repository.</p>";
      return;
    }

    breakdown.forEach((item, idx) => {
      const wrapper = document.createElement("div");
      wrapper.className = "lang-bar-item";

      const labelRow = document.createElement("div");
      labelRow.className = "lang-bar-item__label";

      const left = document.createElement("span");
      left.textContent = item.language;

      const right = document.createElement("span");
      right.textContent = isLive
        ? `${item.percentage}% (${item.file_count} files)`
        : `${item.percentage}% (Sample)`;

      labelRow.appendChild(left);
      labelRow.appendChild(right);

      const track = document.createElement("div");
      track.className = "progress-track";

      const fill = document.createElement("div");
      fill.className =
        `progress-fill ${fillClasses[idx % fillClasses.length]}`;

      fill.style.width =
        `${Math.max(4, Math.min(100, Number(item.percentage) || 0))}%`;

      track.appendChild(fill);
      wrapper.appendChild(labelRow);
      wrapper.appendChild(track);
      analysisLangBars.appendChild(wrapper);
    });
  }

  function renderLiveAnalysisDetails(data) {
    const repo = data.repository || {};
    const arch = data.architecture_summary || {};
    const symbols = data.extracted_symbols || {
      classes: [],
      functions: []
    };

    const deps = data.dependencies || {
      edges: [],
      external_packages: []
    };

    const entryPoints = data.entry_points || [];

    if (analysisArchOverview) {
      analysisArchOverview.textContent =
        arch.overview || "Architecture summary unavailable.";
    }

    if (analysisEntryPoints) {
      analysisEntryPoints.innerHTML = "";

      if (entryPoints.length === 0) {
        const emptyPill = document.createElement("span");
        emptyPill.className = "chip-sample";
        emptyPill.textContent = "No standard entry points detected";
        analysisEntryPoints.appendChild(emptyPill);
      } else {
        entryPoints.slice(0, 8).forEach((ep) => {
          const pill = document.createElement("span");
          pill.className = "meta-pill";
          pill.textContent =
            `${ep.path} (${(ep.reasons || []).join(", ")})`;

          analysisEntryPoints.appendChild(pill);
        });
      }
    }

    const classCount = (symbols.classes || []).length;
    const fnCount = (symbols.functions || []).length;
    const edgeCount =
      deps.edge_count || (deps.edges || []).length;

    if (analysisSymbolsNote) {
      analysisSymbolsNote.textContent =
        `${classCount} classes/structs, ${fnCount} functions/methods, and ${edgeCount} internal dependency edges in ${repo.full_name || "this repository"}.`;
    }

    if (analysisSymbolsList) {
      analysisSymbolsList.innerHTML = "";

      const rows = [];

      (symbols.classes || []).slice(0, 6).forEach((cls) => {
        rows.push({
          name: `${cls.kind}: ${cls.name}`,
          meta: `${cls.file}:${cls.line}`
        });
      });

      (symbols.functions || []).slice(0, 8).forEach((fn) => {
        const prefix = fn.parent ? `${fn.parent}.` : "";

        rows.push({
          name: `${fn.kind}: ${prefix}${fn.name}()`,
          meta: `${fn.file}:${fn.line}`
        });
      });

      (deps.edges || []).slice(0, 6).forEach((edge) => {
        rows.push({
          name: `${edge.source} -> ${edge.target}`,
          meta: `import: ${edge.import}`
        });
      });

      if (rows.length === 0) {
        const emptyMsg = document.createElement("p");
        emptyMsg.className = "subpanel__note";
        emptyMsg.textContent =
          "No symbols or internal edges extracted for the indexed files.";

        analysisSymbolsList.appendChild(emptyMsg);
      } else {
        rows.forEach((r) => {
          const row = document.createElement("div");
          row.className = "symbol-row";

          const nameEl = document.createElement("span");
          nameEl.className = "symbol-row__name";
          nameEl.textContent = r.name;

          const metaEl = document.createElement("span");
          metaEl.className = "symbol-row__meta";
          metaEl.textContent = r.meta;

          row.appendChild(nameEl);
          row.appendChild(metaEl);
          analysisSymbolsList.appendChild(row);
        });
      }
    }
  }

  function applyLiveAnalysis(data) {
    state.mode = "live";
    state.liveAnalysis = data;
    state.sessionId = null;

    const repo = data.repository || {};
    state.currentRepoSlug = repo.full_name;

    setSourceBadges(true);

    if (ovRepoName) {
      ovRepoName.textContent = repo.full_name || "Unknown repository";
    }

    const metaBits = [
      `Branch: ${repo.default_branch || "Unknown"}`,
      `${repo.stars || 0} stars`,
      `${repo.forks || 0} forks`
    ];

    if (ovRepoNote) {
      ovRepoNote.textContent = repo.description
        ? `${repo.description} (${metaBits.join(" • ")})`
        : metaBits.join(" • ");
    }

    const breakdown = data.supported_language_breakdown || [];
    const topSupported =
      breakdown.length > 0 ? breakdown[0].language : null;

    const displayLang =
      topSupported || repo.primary_language || "Not detected";

    const dotClass =
      LANGUAGE_DOT_CLASS[displayLang] || "lang-dot--python";

    if (ovLanguage) {
      ovLanguage.innerHTML =
        `<span class="lang-dot ${dotClass}" aria-hidden="true"></span><span>${escapeHtml(displayLang)}</span>`;
    }

    if (ovLanguageNote) {
      if (breakdown.length > 0) {
        ovLanguageNote.textContent = breakdown
          .slice(0, 3)
          .map((b) => `${b.language} ${b.percentage}%`)
          .join(" • ");
      } else {
        ovLanguageNote.textContent = repo.primary_language
          ? `GitHub primary: ${repo.primary_language} (outside 5-language AST set)`
          : "No supported source files detected";
      }
    }

    if (ovFileCount) {
      ovFileCount.textContent = `${data.total_file_count || 0} files`;
    }

    if (ovFileNote) {
      ovFileNote.textContent =
        `${data.supported_file_count || 0} supported • ${data.indexed_file_count || 0} AST-indexed`;
    }

    const vec = data.vector_index || {};
    const chunksCount = vec.chunks_indexed || 0;

    if (ovStatusWrap) {
      ovStatusWrap.className = "status-badge status-badge--ready";
    }

    if (ovStatusText) {
      ovStatusText.textContent =
        data.analysis_status === "partial"
          ? "Partial Index Ready"
          : "Analysis Complete";
    }

    const symbolClasses =
      (data.extracted_symbols?.classes || []).length;

    const symbolFns =
      (data.extracted_symbols?.functions || []).length;

    if (ovStatusNote) {
      ovStatusNote.textContent =
        vec.status === "indexed"
          ? `${symbolClasses} classes, ${symbolFns} functions • ${chunksCount} vector chunks in PostgreSQL`
          : `${symbolClasses} classes, ${symbolFns} functions (Vector status: ${vec.status || "unavailable"})`;
    }

    if (ovTreeLabel) {
      ovTreeLabel.textContent =
        `Repository Structure (${repo.name || "Repository"})`;
    }

    if (ovStructureTree) {
      const codeEl = ovStructureTree.querySelector("code");

      if (codeEl) {
        codeEl.textContent =
          data.directory_structure?.ascii_tree ||
          `${repo.name || "Repository"}/ (empty)`;
      }
    }

    if (topbarRepoName) {
      topbarRepoName.textContent = repo.full_name || "";
    }

    if (analysisLangNote) {
      analysisLangNote.textContent =
        `Detected across ${data.supported_file_count || 0} supported source files in ${repo.full_name}`;
    }

    renderLanguageBreakdown(breakdown, true);
    renderLiveAnalysisDetails(data);

    const indexedFiles = data.indexed_files || [];

    state.files =
      indexedFiles.length > 0
        ? indexedFiles
        : [
            {
              path: "README (No indexed source files)",
              language: repo.primary_language || "Text",
              content_preview:
                "No Python, C, C++, Java, or JavaScript files within the size limit were indexed for this repository."
            }
          ];

    state.activeFilePath = state.files[0].path;

    if (explorerDesc) {
      explorerDesc.textContent =
        `Inspecting ${indexedFiles.length} AST-indexed source files fetched from ${repo.full_name}.`;
    }

    if (explorerTreeHeader) {
      explorerTreeHeader.textContent =
        `Indexed Files (${indexedFiles.length})`;
    }

    renderCodeExplorer();

    if (chatModeBannerText) {
      chatModeBannerText.textContent =
        vec.status === "indexed"
          ? "pgvector RAG Ready • Sentence-Transformers"
          : "AST Indexed • Vector Store Notice";
    }

    if (chatContextLabel) {
      chatContextLabel.textContent =
        `Live Repo: ${repo.full_name} (${chunksCount} pgvector chunks • PostgreSQL history active)`;
    }

    if (chatDisclaimerText) {
      chatDisclaimerText.textContent =
        "Connected to PostgreSQL + pgvector + Sentence-Transformers + LangChain. Responses are generated using the configured LLM endpoint.";
    }

    if (clearChatBtn) {
      clearChatBtn.textContent = "New Chat Session";
    }

    state.messages = [
      {
        role: "ai",
        text:
          `Analyzed \`${repo.full_name}\` (${data.total_file_count || 0} total files, ${data.indexed_file_count || 0} AST-indexed, ${chunksCount} vector chunks stored in PostgreSQL). Ask any architectural or implementation question below.`,
        modeLabel: "RAG Ready",
        sources: [],
        time: getTimeStamp()
      }
    ];

    renderMessages();
    fetchPersistedHistory();
  }

  function restoreDemoMode() {
    state.mode = "demo";
    state.liveAnalysis = null;
    state.sessionId = null;
    state.currentRepoSlug = "acme/reponexus-demo";
    state.files = DEMO_FILES.slice();
    state.activeFilePath = DEMO_FILES[0].path;

    setSourceBadges(false);

    if (ovRepoName) {
      ovRepoName.textContent = "acme/reponexus-demo";
    }

    if (ovRepoNote) {
      ovRepoNote.textContent = "Placeholder repository identifier";
    }

    if (ovLanguage) {
      ovLanguage.innerHTML =
        "<span class=\"lang-dot lang-dot--python\" aria-hidden=\"true\"></span><span>Python</span>";
    }

    if (ovLanguageNote) {
      ovLanguageNote.textContent = "Sample language detection result";
    }

    if (ovFileCount) {
      ovFileCount.textContent = "42 files";
    }

    if (ovFileNote) {
      ovFileNote.textContent = "Mock file count for layout preview";
    }

    if (ovStatusWrap) {
      ovStatusWrap.className = "status-badge status-badge--ready";
    }

    if (ovStatusText) {
      ovStatusText.textContent = "Sample Loaded";
    }

    if (ovStatusNote) {
      ovStatusNote.textContent =
        "Submit a GitHub URL above for live analysis";
    }

    if (ovTreeLabel) {
      ovTreeLabel.textContent = "Repository Structure (Sample Tree)";
    }

    if (ovStructureTree) {
      const codeEl = ovStructureTree.querySelector("code");

      if (codeEl) {
        codeEl.textContent = DEMO_TREE_TEXT;
      }
    }

    if (topbarRepoName) {
      topbarRepoName.textContent =
        "Sample: acme/reponexus-demo";
    }

    if (analysisLangNote) {
      analysisLangNote.textContent =
        "Illustrative distribution (placeholder values)";
    }

    renderLanguageBreakdown(
      [
        { language: "Python", percentage: 58, file_count: 0 },
        { language: "JavaScript", percentage: 24, file_count: 0 },
        { language: "C / C++", percentage: 11, file_count: 0 },
        { language: "Java", percentage: 7, file_count: 0 }
      ],
      false
    );

    if (analysisArchOverview) {
      analysisArchOverview.textContent =
        "Submit a public GitHub URL to generate an AST-backed architecture summary.";
    }

    if (analysisEntryPoints) {
      analysisEntryPoints.innerHTML = "";
    }

    if (analysisSymbolsNote) {
      analysisSymbolsNote.textContent =
        "Classes, functions, and cross-file dependency edges appear here after live analysis.";
    }

    if (analysisSymbolsList) {
      analysisSymbolsList.innerHTML = "";
    }

    if (explorerDesc) {
      explorerDesc.textContent =
        "Browse sample project files below or analyze a GitHub repository to inspect live indexed source files.";
    }

    if (explorerTreeHeader) {
      explorerTreeHeader.textContent = "Files (Sample)";
    }

    renderCodeExplorer();

    if (chatModeBannerText) {
      chatModeBannerText.textContent =
        "Demo Mode — Sample Responses";
    }

    if (chatContextLabel) {
      chatContextLabel.textContent =
        "Demo Context: Sample Repository";
    }

    if (chatDisclaimerText) {
      chatDisclaimerText.textContent =
        "Demo Mode active. Analyze a public GitHub repository above to enable PostgreSQL + pgvector semantic search and RAG chat.";
    }

    if (clearChatBtn) {
      clearChatBtn.textContent = "Reset Demo Chat";
    }

    setUrlFeedback(
      "Demo Mode active. Enter a public GitHub URL above to run real backend analysis.",
      "neutral"
    );

    resetDemoChat();
  }

  async function runLiveRepositoryAnalysis(parsedRepo) {
    if (state.isAnalyzing) return;

    state.isAnalyzing = true;

    if (analyzeBtn) {
      analyzeBtn.disabled = true;
      analyzeBtn.classList.add("is-loading");

      const label = analyzeBtn.querySelector(".btn__label");

      if (label) {
        label.textContent = "Analyzing...";
      }
    }

    if (overviewGrid) {
      overviewGrid.classList.add("is-loading");
    }

    if (ovStatusWrap) {
      ovStatusWrap.className = "status-badge status-badge--analyzing";
    }

    if (ovStatusText) {
      ovStatusText.textContent = "Ingesting & Embedding...";
    }

    setUrlFeedback(
      `Fetching ${parsedRepo.slug}, running Tree-sitter AST analysis, and indexing embeddings in PostgreSQL + pgvector...`,
      "success"
    );

    const requestBody = {
      repo_url: parsedRepo.normalizedUrl
    };

    try {
      const response = await fetch(`${API_BASE_URL}/api/analyze`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify(requestBody)
      });

      const payload = await response.json().catch(() => null);

      if (!response.ok) {
        const errorMessage =
          (payload && payload.error) ||
          `Backend returned HTTP ${response.status} while analyzing ${parsedRepo.slug}.`;

        throw new Error(errorMessage);
      }

      if (!payload || payload.status !== "success") {
        throw new Error(
          "Unexpected response payload from RepoNexus backend."
        );
      }

      applyLiveAnalysis(payload);

      const chunksCount =
        payload.vector_index?.chunks_indexed || 0;

      setUrlFeedback(
        `Analysis complete for ${payload.repository.full_name} (${payload.indexed_file_count} files AST-indexed, ${chunksCount} pgvector chunks).`,
        "success"
      );
    } catch (err) {
      const targetBackend = API_BASE_URL || window.location.origin;
      const message =
        err instanceof TypeError
          ? `Could not reach the Flask backend at ${targetBackend}. Ensure the server is running.`
          : err.message;

      setUrlFeedback(message, "error");

      if (ovStatusWrap) {
        ovStatusWrap.className = "status-badge status-badge--error";
      }

      if (ovStatusText) {
        ovStatusText.textContent = "Analysis Failed";
      }

      if (ovStatusNote) {
        ovStatusNote.textContent = message;
      }
    } finally {
      state.isAnalyzing = false;

      if (analyzeBtn) {
        analyzeBtn.disabled = false;
        analyzeBtn.classList.remove("is-loading");

        const label = analyzeBtn.querySelector(".btn__label");

        if (label) {
          label.textContent = "Analyze Repository";
        }
      }

      if (overviewGrid) {
        overviewGrid.classList.remove("is-loading");
      }
    }
  }

  // ------------------------------------------------------------------------
  // 6. Code Intelligence Chat (PostgreSQL History + pgvector RAG)
  // ------------------------------------------------------------------------

  function generateDemoResponse(questionText) {
    const normalized = questionText.trim().toLowerCase();

    if (DEMO_QA_MAP[normalized]) {
      return DEMO_QA_MAP[normalized];
    }

    if (normalized.includes("auth")) {
      return DEMO_QA_MAP["where is authentication implemented?"];
    }

    if (
      normalized.includes("backend") ||
      normalized.includes("architecture")
    ) {
      return DEMO_QA_MAP["explain the backend architecture"];
    }

    if (normalized.includes("database")) {
      return DEMO_QA_MAP["which files handle database operations?"];
    }

    if (normalized.includes("explain this project")) {
      return DEMO_QA_MAP["explain this project"];
    }

    return (
      `Demo Mode response for "${questionText.trim()}": ` +
      "Submit a public GitHub URL above to analyze a real repository and query it using PostgreSQL + pgvector RAG."
    );
  }

  function renderMessages() {
    if (!chatMessagesEl) return;

    chatMessagesEl.innerHTML = "";

    state.messages.forEach((msg) => {
      const row = document.createElement("div");
      row.className = `chat-msg chat-msg--${msg.role}`;

      const avatar = document.createElement("span");
      avatar.className = `chat-avatar chat-avatar--${msg.role}`;
      avatar.setAttribute("aria-hidden", "true");
      avatar.textContent = msg.role === "ai" ? "RN" : "YOU";

      const bubble = document.createElement("div");
      bubble.className = "chat-msg__bubble";

      const head = document.createElement("div");
      head.className = "chat-msg__head";

      const author = document.createElement("strong");
      author.textContent =
        msg.role === "ai" ? "RepoNexus Assistant" : "Developer";

      const time = document.createElement("span");
      time.textContent = msg.time;

      head.appendChild(author);
      head.appendChild(time);

      if (msg.role === "ai") {
        const tag = document.createElement("span");
        tag.className = "chat-msg__tag";
        tag.textContent =
          msg.modeLabel || (state.mode === "live" ? "RAG" : "Demo Mode");

        head.appendChild(tag);
      }

      const body = document.createElement("p");
      body.innerHTML = formatInlineCode(msg.text);

      bubble.appendChild(head);
      bubble.appendChild(body);

      if (
        msg.role === "ai" &&
        Array.isArray(msg.sources) &&
        msg.sources.length > 0
      ) {
        const sourcesBar = document.createElement("div");
        sourcesBar.className = "chat-sources";

        msg.sources.slice(0, 5).forEach((src) => {
          const chip = document.createElement("button");
          chip.type = "button";
          chip.className = "source-chip";

          chip.textContent =
            `${src.file_path}:${src.start_line}-${src.end_line}`;

          chip.title =
            src.score !== null
              ? `Similarity score: ${src.score}`
              : "Open in Code Explorer";

          chip.addEventListener("click", () => {
            if (src.file_path === "__architecture_summary__") {
              switchSection("analysis");
              return;
            }

            const match = state.files.find(
              (f) => f.path === src.file_path
            );

            if (match) {
              state.activeFilePath = match.path;
              renderCodeExplorer();
              switchSection("explorer");
            }
          });

          sourcesBar.appendChild(chip);
        });

        bubble.appendChild(sourcesBar);
      }

      row.appendChild(avatar);
      row.appendChild(bubble);
      chatMessagesEl.appendChild(row);
    });

    chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;

    if (state.mode === "demo") {
      renderHistoryList(
        state.messages.map((m) => ({
          repo_slug: state.currentRepoSlug,
          role: m.role === "ai" ? "assistant" : "user",
          content: m.text,
          mode: "demo",
          created_at: m.time
        }))
      );
    }
  }

  function renderHistoryList(items) {
    if (!historyListEl || !historyCountBadge) return;

    historyCountBadge.textContent = String(items.length);
    historyListEl.innerHTML = "";

    if (items.length === 0) {
      historyListEl.innerHTML =
        "<p class=\"subpanel__note\">No saved chat messages yet. Ask a question on the Dashboard to record history.</p>";
      return;
    }

    items.forEach((msg) => {
      const item = document.createElement("article");
      item.className = "history-item";

      const meta = document.createElement("div");
      meta.className = "history-item__meta";

      const who = document.createElement("strong");

      const roleTitle =
        msg.role === "assistant"
          ? "RepoNexus Assistant"
          : "Developer Query";

      const sessionTag = msg.session_id
        ? ` • #${String(msg.session_id).slice(0, 8)}`
        : "";
      who.textContent =
        `${roleTitle} • ${msg.repo_slug || "Session"}${sessionTag} (${msg.mode || "chat"})`;

      const time = document.createElement("span");
      time.textContent = msg.created_at || "";

      meta.appendChild(who);
      meta.appendChild(time);

      const text = document.createElement("p");
      text.className = "history-item__text";
      text.innerHTML = formatInlineCode(msg.content || "");

      item.appendChild(meta);
      item.appendChild(text);
      historyListEl.appendChild(item);
    });
  }

  async function fetchPersistedHistory() {
    try {
      const query =
        state.mode === "live" && state.currentRepoSlug
          ? `?repo_slug=${encodeURIComponent(state.currentRepoSlug)}`
          : "";
      const res = await fetch(`${API_BASE_URL}/api/history${query}`);

      if (!res.ok) return;

      const data = await res.json();

      if (data && data.status === "success") {
        state.persistedHistory = data.messages || [];

        if (
          state.mode === "live" ||
          state.persistedHistory.length > 0
        ) {
          renderHistoryList(state.persistedHistory);
        }
      }
    } catch (_err) {
      // Backend may be offline when viewing pure static Demo Mode.
    }
  }

  async function clearPersistedHistory() {
    try {
      const query =
        state.mode === "live" && state.currentRepoSlug
          ? `?repo_slug=${encodeURIComponent(state.currentRepoSlug)}`
          : "";
      const res = await fetch(`${API_BASE_URL}/api/history${query}`, {
        method: "DELETE"
      });

      if (res.ok) {
        state.persistedHistory = [];
        state.sessionId = null;
        renderHistoryList([]);
      }
    } catch (_err) {
      // Ignore if backend is unavailable.
    }
  }

  // ------------------------------------------------------------------------
  // 7. Backend Configuration Status & Permanent .env Settings
  // ------------------------------------------------------------------------

  async function fetchBackendSettings() {
    try {
      const res = await fetch(`${API_BASE_URL}/api/config/settings`);
      if (!res.ok) return;

      const data = await res.json();
      if (!data || data.status !== "success") return;

      if (settingLlmBaseUrl) {
        settingLlmBaseUrl.value = data.llm_base_url || "";
      }
      if (settingLlmModel) {
        settingLlmModel.value = data.llm_model || "";
      }

      // Secrets are never returned in plaintext; clear fields and update status indicators.
      if (settingGithubToken) {
        settingGithubToken.value = "";
        settingGithubToken.placeholder = data.github_token_configured
          ? "Configured on server (leave blank to keep)"
          : "ghp_... (not configured)";
      }
      if (settingGithubTokenStatus) {
        settingGithubTokenStatus.textContent = data.github_token_configured
          ? "Configured"
          : "Not configured";
      }

      if (settingLlmApiKey) {
        settingLlmApiKey.value = "";
        settingLlmApiKey.placeholder = data.llm_api_key_configured
          ? "Configured on server (leave blank to keep)"
          : "Enter Gemini / OpenAI-compatible API key";
      }
      if (settingLlmKeyStatus) {
        settingLlmKeyStatus.textContent = data.llm_api_key_configured
          ? "Configured"
          : "Not configured";
      }

      const canEdit = data.editable_locally !== false;
      if (saveApiSettingsBtn) {
        saveApiSettingsBtn.disabled = !canEdit;
      }
      if (settingEnvNote && !canEdit) {
        settingEnvNote.textContent =
          "Production environment detected: API credentials are managed securely via Render environment variables and cannot be edited from the browser.";
      }
    } catch (_err) {
      if (settingGithubTokenStatus) settingGithubTokenStatus.textContent = "Offline";
      if (settingLlmKeyStatus) settingLlmKeyStatus.textContent = "Offline";
    }
  }

  async function saveBackendSettings() {
    if (!saveApiSettingsBtn) return;

    saveApiSettingsBtn.disabled = true;
    if (apiSettingsFeedback) {
      apiSettingsFeedback.textContent = "Saving settings to backend...";
      apiSettingsFeedback.className = "form-feedback";
    }

    const payload = {
      llm_base_url: settingLlmBaseUrl ? settingLlmBaseUrl.value.trim() : "",
      llm_model: settingLlmModel ? settingLlmModel.value.trim() : "",
      github_token: settingGithubToken ? settingGithubToken.value.trim() : "",
      llm_api_key: settingLlmApiKey ? settingLlmApiKey.value.trim() : ""
    };

    try {
      const res = await fetch(`${API_BASE_URL}/api/config/settings`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      const data = await res.json().catch(() => null);
      if (!res.ok || !data || data.status !== "success") {
        throw new Error((data && data.error) || `Failed to save settings (HTTP ${res.status}).`);
      }

      if (apiSettingsFeedback) {
        apiSettingsFeedback.textContent = data.message || "Settings saved permanently.";
        apiSettingsFeedback.className = "form-feedback is-success";
      }

      await fetchBackendSettings();
      await fetchBackendConfigStatus();
    } catch (err) {
      if (apiSettingsFeedback) {
        apiSettingsFeedback.textContent = err.message || "Could not save settings.";
        apiSettingsFeedback.className = "form-feedback is-error";
      }
      saveApiSettingsBtn.disabled = false;
    }
  }

  async function fetchBackendConfigStatus() {
    if (!settingStackStatusText || !settingStackBadge) return;

    try {
      const res = await fetch(`${API_BASE_URL}/api/config/status`);

      if (!res.ok) {
        throw new Error("Status unavailable");
      }

      const data = await res.json();

      const postgresReady = Boolean(data.postgresql_ready);
      const pgvectorReady = Boolean(data.pgvector_ready);

      const embeddingReady = Boolean(data.embedding_model);
      const llmReady = Boolean(data.llm_configured);
      const ghReady = Boolean(data.github_token_configured);

      settingStackStatusText.textContent =
        `PostgreSQL: ${postgresReady ? "Ready" : "Unavailable"} • ` +
        `pgvector: ${pgvectorReady ? "Ready" : "Unavailable"} • ` +
        `Embeddings: ${embeddingReady ? data.embedding_model : "Unavailable"} • ` +
        `GitHub Token: ${ghReady ? "Configured" : "Public mode"} • ` +
        `LLM: ${llmReady ? `Configured (${data.llm_model || "Model"})` : "Not configured (retrieval-only fallback)"}`;

      const storageReady = postgresReady && pgvectorReady;
      const vectorSearchReady = storageReady && embeddingReady;
      const fullRagReady = vectorSearchReady && llmReady;

      settingStackBadge.className =
        fullRagReady || vectorSearchReady
          ? "status-badge status-badge--ready"
          : storageReady
            ? "status-badge status-badge--neutral"
            : "status-badge status-badge--neutral";

      settingStackBadge.textContent =
        fullRagReady
          ? "Full RAG Ready"
          : vectorSearchReady
            ? "Vector Search Ready"
            : storageReady
              ? "Storage Ready • Embeddings Needed"
              : "Setup Required";
    } catch (_err) {
      settingStackStatusText.textContent =
        `Flask backend not reachable at ${API_BASE_URL || window.location.origin}. Ensure the backend server is running to enable live analysis and RAG.`;

      settingStackBadge.className =
        "status-badge status-badge--neutral";

      settingStackBadge.textContent = "Backend Offline";
    }
  }

  function appendMessage(role, text, options = {}) {
    state.messages.push({
      role,
      text,
      modeLabel: options.modeLabel,
      sources: options.sources || [],
      time: getTimeStamp()
    });

    renderMessages();
  }

  function showTypingIndicator() {
    if (!chatMessagesEl) return;

    const row = document.createElement("div");
    row.id = "chat-typing-row";
    row.className = "chat-msg chat-msg--ai";

    row.innerHTML = [
      "<span class=\"chat-avatar chat-avatar--ai\" aria-hidden=\"true\">RN</span>",
      "<div class=\"chat-msg__bubble\">",
      "  <div class=\"chat-typing\" aria-label=\"Generating response\">",
      "    <span class=\"typing-dot\"></span>",
      "    <span class=\"typing-dot\"></span>",
      "    <span class=\"typing-dot\"></span>",
      "  </div>",
      "</div>"
    ].join("");

    chatMessagesEl.appendChild(row);
    chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
  }

  async function submitChatQuestion(rawQuestion) {
    const question = rawQuestion.trim();

    if (!question || state.isChatResponding) return;

    state.isChatResponding = true;

    if (chatInput) {
      chatInput.value = "";
    }

    updateChatSendState();

    appendMessage("user", question);
    showTypingIndicator();

    if (state.mode !== "live") {
      window.setTimeout(() => {
        const typingRow = document.getElementById("chat-typing-row");

        if (typingRow) {
          typingRow.remove();
        }

        appendMessage(
          "ai",
          generateDemoResponse(question),
          { modeLabel: "Demo Mode" }
        );

        state.isChatResponding = false;
        updateChatSendState();
      }, 300);

      return;
    }

    const body = {
      repo_slug: state.currentRepoSlug,
      question,
      session_id: state.sessionId
    };

    try {
      const response = await fetch(`${API_BASE_URL}/api/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify(body)
      });

      const payload = await response.json().catch(() => null);

      const typingRow = document.getElementById("chat-typing-row");

      if (typingRow) {
        typingRow.remove();
      }

      if (
        !response.ok ||
        !payload ||
        payload.status !== "success"
      ) {
        const errMsg =
          (payload && payload.error) ||
          `Chat request failed (HTTP ${response.status}).`;

        appendMessage("ai", errMsg, {
          modeLabel: "Error"
        });
      } else {
        state.sessionId =
          payload.session_id || state.sessionId;

        const modeLabels = {
          rag_llm: `RAG • ${payload.model_used || "LLM"}`,
          rag_retrieval_only: "pgvector Retrieval",
          rag_llm_error: "Retrieval + LLM Error",
          not_indexed: "Not Indexed"
        };

        appendMessage("ai", payload.answer, {
          modeLabel: modeLabels[payload.mode] || "RAG",
          sources: payload.sources || []
        });

        fetchPersistedHistory();
      }
    } catch (_err) {
      const typingRow = document.getElementById("chat-typing-row");

      if (typingRow) {
        typingRow.remove();
      }

      appendMessage(
        "ai",
        `Could not reach \`/api/chat\` on ${API_BASE_URL || window.location.origin}. Ensure the backend server is running.`,
        { modeLabel: "Network Error" }
      );
    } finally {
      state.isChatResponding = false;
      updateChatSendState();
    }
  }

  function resetDemoChat() {
    state.sessionId = null;

    state.messages = [
      {
        role: "ai",
        text:
          state.mode === "live"
            ? `Started a fresh RAG chat session for \`${state.currentRepoSlug}\`. Ask a question below.`
            : "Welcome to RepoNexus. Submit any public GitHub URL above to analyze real code with Tree-sitter + PostgreSQL + pgvector, or test the suggested prompts in Demo Mode.",
        modeLabel: state.mode === "live" ? "RAG Ready" : "Demo Mode",
        sources: [],
        time: getTimeStamp()
      }
    ];

    renderMessages();
  }

  function updateChatSendState() {
    if (!chatSendBtn || !chatInput) return;

    chatSendBtn.disabled =
      state.isChatResponding ||
      chatInput.value.trim().length === 0;
  }

  // ------------------------------------------------------------------------
  // 8. Code Explorer
  // ------------------------------------------------------------------------

  function renderCodeExplorer() {
    if (!explorerFileList) return;

    explorerFileList.innerHTML = "";

    state.files.forEach((file) => {
      const li = document.createElement("li");

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "file-btn";
      btn.textContent = file.path;
      btn.title = file.path;

      if (file.path === state.activeFilePath) {
        btn.classList.add("is-active");

        if (explorerActivePath) {
          explorerActivePath.textContent = file.path;
        }

        if (explorerActiveLang) {
          explorerActiveLang.textContent =
            file.language || "Source";
        }

        if (explorerCodeContent) {
          const codeElement =
            explorerCodeContent.querySelector("code");

          if (codeElement) {
            codeElement.textContent =
              file.content_preview || file.content || "";
          }
        }
      }

      btn.addEventListener("click", () => {
        state.activeFilePath = file.path;
        renderCodeExplorer();
      });

      li.appendChild(btn);
      explorerFileList.appendChild(li);
    });
  }

  // ------------------------------------------------------------------------
  // 9. Event Listeners & Initialization
  // ------------------------------------------------------------------------

  function bindEvents() {
    navItems.forEach((btn) => {
      btn.addEventListener("click", () => {
        switchSection(btn.dataset.section);
      });
    });

    document.querySelectorAll("[data-jump-section]").forEach((el) => {
      el.addEventListener("click", () => {
        switchSection(el.dataset.jumpSection);
      });
    });

    document.querySelectorAll("[data-nav-link]").forEach((el) => {
      el.addEventListener("click", (event) => {
        event.preventDefault();
        switchSection(el.dataset.navLink);
      });
    });

    if (sidebarCollapseBtn) {
      sidebarCollapseBtn.addEventListener("click", () => {
        toggleDesktopSidebar();
      });
    }

    if (mobileMenuBtn) {
      mobileMenuBtn.addEventListener("click", openMobileSidebar);
    }

    if (sidebarBackdrop) {
      sidebarBackdrop.addEventListener("click", closeMobileSidebar);
    }

    document.addEventListener("keydown", (event) => {
      if (
        event.key === "Escape" &&
        appShell &&
        appShell.classList.contains("is-mobile-sidebar-open")
      ) {
        closeMobileSidebar();
      }
    });

    window.addEventListener("resize", positionNavIndicator);

    if (repoUrlInput) {
      repoUrlInput.addEventListener("input", () => {
        if (clearUrlBtn) {
          clearUrlBtn.hidden = repoUrlInput.value.length === 0;
        }

        if (
          repoInputWrapper &&
          repoInputWrapper.classList.contains("is-invalid")
        ) {
          setUrlFeedback(
            "Enter a public GitHub URL (https://github.com/owner/repo) to analyze.",
            "neutral"
          );
        }
      });
    }

    if (clearUrlBtn) {
      clearUrlBtn.addEventListener("click", () => {
        if (repoUrlInput) {
          repoUrlInput.value = "";
          repoUrlInput.focus();
        }

        clearUrlBtn.hidden = true;

        setUrlFeedback(
          "Enter a public GitHub URL (https://github.com/owner/repo) to analyze.",
          "neutral"
        );
      });
    }

    presetChips.forEach((chip) => {
      chip.addEventListener("click", () => {
        if (!repoUrlInput) return;

        repoUrlInput.value = chip.dataset.sampleUrl;

        if (clearUrlBtn) {
          clearUrlBtn.hidden = false;
        }

        setUrlFeedback(
          "Public repository URL inserted — click Analyze Repository.",
          "success"
        );

        repoUrlInput.focus();
      });
    });

    if (resetDemoBtn) {
      resetDemoBtn.addEventListener("click", restoreDemoMode);
    }

    if (analyzeForm) {
      analyzeForm.addEventListener("submit", (event) => {
        event.preventDefault();

        const result = validateGitHubUrl(
          repoUrlInput ? repoUrlInput.value : ""
        );

        if (!result.valid) {
          setUrlFeedback(result.error, "error");

          if (repoUrlInput) {
            repoUrlInput.focus();
          }

          return;
        }

        runLiveRepositoryAnalysis(result);
      });
    }

    if (chatInput) {
      chatInput.addEventListener("input", updateChatSendState);
    }

    if (chatForm) {
      chatForm.addEventListener("submit", (event) => {
        event.preventDefault();

        submitChatQuestion(
          chatInput ? chatInput.value : ""
        );
      });
    }

    suggestionChips.forEach((chip) => {
      chip.addEventListener("click", () => {
        const question = chip.dataset.question;

        if (chatInput) {
          chatInput.value = question;
        }

        updateChatSendState();
        submitChatQuestion(question);
      });
    });

    if (clearChatBtn) {
      clearChatBtn.addEventListener("click", resetDemoChat);
    }

    if (clearPersistedHistoryBtn) {
      clearPersistedHistoryBtn.addEventListener(
        "click",
        clearPersistedHistory
      );
    }

    if (askAboutFileBtn) {
      askAboutFileBtn.addEventListener("click", () => {
        const cleanFile =
          state.activeFilePath.replace(" (Sample)", "");

        switchSection("dashboard");

        submitChatQuestion(
          `Explain the role of \`${cleanFile}\` in this project`
        );
      });
    }

    if (settingCompactSidebar) {
      settingCompactSidebar.addEventListener("change", () => {
        toggleDesktopSidebar(settingCompactSidebar.checked);
      });
    }

    if (settingReducedMotion) {
      settingReducedMotion.addEventListener("change", () => {
        document.body.classList.toggle(
          "reduce-motion",
          settingReducedMotion.checked
        );
      });
    }

    if (saveApiSettingsBtn) {
      saveApiSettingsBtn.addEventListener("click", saveBackendSettings);
    }
  }

  function init() {
    resetDemoChat();
    renderCodeExplorer();
    updateChatSendState();
    bindEvents();

    fetchBackendConfigStatus();
    fetchBackendSettings();
    fetchPersistedHistory();

    window.requestAnimationFrame(positionNavIndicator);
  }

  init();

})();
