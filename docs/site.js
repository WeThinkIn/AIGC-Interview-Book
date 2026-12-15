const menuToggle = document.getElementById("menu-toggle");
const siteNav = document.getElementById("site-nav");
const footerYear = document.getElementById("footer-year");
const header = document.querySelector(".site-header");
const particleField = document.getElementById("particle-field");
const highlightsRoot = document.getElementById("highlights-root");
const githubStars = document.getElementById("github-stars");
const deepseekSearchForm = document.getElementById("deepseek-search-form");
const deepseekApiKey = document.getElementById("deepseek-api-key");
const deepseekRememberKey = document.getElementById("deepseek-remember-key");
const deepseekQuery = document.getElementById("deepseek-query");
const deepseekSubmit = document.getElementById("deepseek-submit");
const deepseekStatus = document.getElementById("deepseek-status");
const deepseekResult = document.getElementById("deepseek-result");
const deepseekMeta = document.getElementById("deepseek-meta");
const deepseekAnswer = document.getElementById("deepseek-answer");
const deepseekCitations = document.getElementById("deepseek-citations");
const deepseekSourceList = document.getElementById("deepseek-source-list");

const DEEPSEEK_SEARCH_ENDPOINT = "https://api.deepseek.com/chat/completions";
const DEEPSEEK_SEARCH_MODEL = "deepseek-flash";
const DEEPSEEK_KEY_STORAGE = "aigc-deepseek-api-key";
const DEEPSEEK_SEARCH_TIMEOUT = 120000;

const formatStarCount = (count) => {
  if (!Number.isFinite(count)) {
    return "Star";
  }

  if (count >= 1000) {
    return `${(Math.round(count / 100) / 10).toFixed(1)}+k`;
  }

  return String(count);
};

const renderGithubStars = async () => {
  if (!githubStars || !window.fetch) {
    return;
  }

  try {
    const response = await fetch("https://api.github.com/repos/WeThinkIn/AIGC-Interview-Book", {
      headers: {
        Accept: "application/vnd.github+json",
      },
    });

    if (!response.ok) {
      throw new Error("GitHub API unavailable");
    }

    const repo = await response.json();
    githubStars.textContent = formatStarCount(repo.stargazers_count);
  } catch {
    githubStars.textContent = "Star";
  }
};

const readSessionValue = (key) => {
  try {
    return window.sessionStorage.getItem(key) ?? "";
  } catch {
    return "";
  }
};

const writeSessionValue = (key, value) => {
  try {
    if (value) {
      window.sessionStorage.setItem(key, value);
    } else {
      window.sessionStorage.removeItem(key);
    }
  } catch {
    // Session storage can be unavailable in private browsing modes.
  }
};

const setDeepSeekStatus = (message, tone = "info") => {
  if (!deepseekStatus) {
    return;
  }

  deepseekStatus.textContent = message;
  deepseekStatus.className = `search-status is-${tone}`;
  deepseekStatus.hidden = !message;
};

const setDeepSeekBusy = (busy) => {
  if (deepseekSubmit) {
    deepseekSubmit.disabled = busy;
    deepseekSubmit.textContent = busy ? "搜索中…" : "联网搜索";
  }

  deepseekSearchForm?.setAttribute("aria-busy", String(busy));
};

const persistDeepSeekKey = () => {
  if (!deepseekApiKey || !deepseekRememberKey) {
    return;
  }

  writeSessionValue(DEEPSEEK_KEY_STORAGE, deepseekRememberKey.checked ? deepseekApiKey.value.trim() : "");
};

const readJsonResponse = async (response) => {
  const text = await response.text();

  if (!text.trim()) {
    return null;
  }

  try {
    return JSON.parse(text);
  } catch {
    return { rawText: text };
  }
};

const describeDeepSeekError = (status, payload) => {
  const apiMessage = payload?.error?.message || payload?.message || "";

  if (status === 401) {
    return "API Key 无效或已过期，请检查后重试。";
  }

  if (status === 402) {
    return "DeepSeek 账户余额不足，请充值后重试。";
  }

  if (status === 429) {
    return "请求过于频繁，请稍后再试。";
  }

  return apiMessage || `DeepSeek 接口返回 ${status}。`;
};

const collectDeepSeekSources = (message) => {
  const sourceByUrl = new Map();
  const orderedSources = [];
  const calls = [];
  const annotations = Array.isArray(message?.annotations) ? message.annotations : [];

  const addSource = (rawSource) => {
    if (!rawSource?.url) {
      return null;
    }

    let source = sourceByUrl.get(rawSource.url);

    if (!source) {
      source = {
        url: rawSource.url,
        title: rawSource.title || rawSource.url,
        siteName: rawSource.site_name || "",
        snippet: rawSource.snippet || "",
        publishedAt: rawSource.published_at || rawSource.page_age || "",
      };
      sourceByUrl.set(source.url, source);
      orderedSources.push(source);
    } else {
      source.title = source.title === source.url && rawSource.title ? rawSource.title : source.title;
      source.siteName ||= rawSource.site_name || "";
      source.snippet ||= rawSource.snippet || "";
      source.publishedAt ||= rawSource.published_at || rawSource.page_age || "";
    }

    return source;
  };

  message?.server_tool_calls?.forEach((step) => {
    step?.calls?.forEach((call) => {
      calls.push(call);
      call?.sources?.forEach(addSource);
    });
  });

  const citedSources = [];
  const citedUrls = new Set();

  annotations.forEach((annotation) => {
    const citation = annotation?.url_citation ?? annotation;
    const source = addSource(citation);

    if (source && !citedUrls.has(source.url)) {
      citedUrls.add(source.url);
      citedSources.push(source);
    }
  });

  const otherSources = orderedSources.filter((source) => !citedUrls.has(source.url));

  return {
    annotations,
    calls,
    sources: [...citedSources, ...otherSources],
  };
};

const toCodeUnitIndex = (text, codePointIndex) => {
  if (!Number.isInteger(codePointIndex) || codePointIndex <= 0) {
    return 0;
  }

  let codePoint = 0;
  let offset = 0;

  for (const character of text) {
    if (codePoint >= codePointIndex) {
      break;
    }
    offset += character.length;
    codePoint += 1;
  }

  return offset;
};

const normalizeHttpUrl = (url) => {
  if (typeof url !== "string" || !url) {
    return "";
  }

  try {
    const parsed = new URL(url, window.location.href);
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? parsed.href : "";
  } catch {
    return "";
  }
};

const renderDeepSeekAnswer = (message, sourceNumberByUrl) => {
  if (!deepseekAnswer) {
    return;
  }

  deepseekAnswer.replaceChildren();
  const content = typeof message?.content === "string" ? message.content : "";

  if (!content.trim()) {
    const fallback = document.createElement("p");
    fallback.textContent = "模型没有返回正文，可能触发了内容安全策略或输出长度限制。";
    deepseekAnswer.append(fallback);
    return;
  }

  const appendText = (text) => {
    if (text) {
      deepseekAnswer.append(document.createTextNode(text));
    }
  };

  const appendCitation = (sourceNumber, url, title) => {
    const safeUrl = normalizeHttpUrl(url);

    if (!safeUrl) {
      return;
    }

    const superscript = document.createElement("sup");
    superscript.className = "search-citation-mark";
    const link = document.createElement("a");
    link.href = safeUrl;
    link.target = "_blank";
    link.rel = "noreferrer";
    link.textContent = String(sourceNumber);
    link.title = title || url;
    link.setAttribute("aria-label", `查看来源 ${sourceNumber}${title ? `：${title}` : ""}`);
    superscript.append(link);
    deepseekAnswer.append(superscript);
  };

  const annotations = (Array.isArray(message?.annotations) ? message.annotations : [])
    .map((annotation) => {
      const citation = annotation?.url_citation ?? annotation;
      return {
        url: citation?.url,
        title: citation?.title,
        startIndex: citation?.start_index,
        endIndex: citation?.end_index,
      };
    })
    .filter((citation) => citation.url)
    .sort((left, right) => left.endIndex - right.endIndex);

  let cursor = 0;
  const emitted = new Set();

  annotations.forEach((citation) => {
    const endIndex = toCodeUnitIndex(content, citation.endIndex);
    const startIndex = toCodeUnitIndex(content, citation.startIndex);
    const sourceNumber = sourceNumberByUrl.get(citation.url);
    const key = `${citation.url}:${endIndex}`;

    if (!sourceNumber || endIndex <= cursor || emitted.has(key)) {
      return;
    }

    appendText(content.slice(cursor, Math.max(cursor, startIndex)));
    appendText(content.slice(Math.max(cursor, startIndex), endIndex));
    appendCitation(sourceNumber, citation.url, citation.title);
    emitted.add(key);
    cursor = endIndex;
  });

  appendText(content.slice(cursor));
};

const formatSourceDomain = (url) => {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
};

const renderDeepSeekSources = (sources, sourceNumberByUrl) => {
  if (!deepseekSourceList || !deepseekCitations) {
    return;
  }

  deepseekSourceList.replaceChildren();

  sources.forEach((source) => {
    const safeUrl = normalizeHttpUrl(source.url);

    if (!safeUrl) {
      return;
    }

    const item = document.createElement("li");
    const link = document.createElement("a");
    link.href = safeUrl;
    link.target = "_blank";
    link.rel = "noreferrer";
    link.className = "search-source-title";
    link.textContent = source.title || source.url;

    const meta = document.createElement("span");
    meta.className = "search-source-meta";
    meta.textContent = [source.siteName || formatSourceDomain(source.url), source.publishedAt]
      .filter(Boolean)
      .join(" · ");

    item.append(link);

    if (meta.textContent) {
      item.append(meta);
    }

    if (source.snippet) {
      const snippet = document.createElement("p");
      snippet.textContent = source.snippet;
      item.append(snippet);
    }

    item.dataset.sourceNumber = String(sourceNumberByUrl.get(source.url));
    deepseekSourceList.append(item);
  });

  deepseekCitations.hidden = sources.length === 0;
};

const renderDeepSeekResult = (payload) => {
  const choice = payload?.choices?.[0];
  const message = choice?.message;

  if (!message) {
    throw new Error("DeepSeek 未返回有效回答。");
  }

  const { annotations, calls, sources } = collectDeepSeekSources(message);
  const safeSources = sources.filter((source) => normalizeHttpUrl(source.url));
  const sourceNumberByUrl = new Map(safeSources.map((source, index) => [source.url, index + 1]));

  renderDeepSeekAnswer(message, sourceNumberByUrl);
  renderDeepSeekSources(safeSources, sourceNumberByUrl);

  const queries = Array.from(
    new Set(calls.flatMap((call) => (Array.isArray(call?.action?.queries) ? call.action.queries : []))),
  );
  const toolSearchCount = Number(payload?.usage?.server_tool_use?.tool_search) || 0;
  const metaParts = [];

  if (toolSearchCount) {
    metaParts.push(`搜索 ${toolSearchCount} 次`);
  } else if (calls.length) {
    metaParts.push(`${calls.length} 个工具调用`);
  }

  if (queries.length) {
    metaParts.push(`查询：${queries.join(" / ")}`);
  }

  if (annotations.length) {
    metaParts.push(`${safeSources.length} 条来源`);
  }

  if (!metaParts.length) {
    metaParts.push("未触发联网搜索");
  }

  if (choice?.finish_reason === "length") {
    metaParts.push("输出达到长度上限");
  }

  if (deepseekMeta) {
    deepseekMeta.textContent = metaParts.join(" · ");
  }

  if (deepseekResult) {
    deepseekResult.hidden = false;
  }
};

const initDeepSeekSearch = () => {
  if (!deepseekSearchForm) {
    return;
  }

  const storedKey = readSessionValue(DEEPSEEK_KEY_STORAGE);

  if (storedKey && deepseekApiKey) {
    deepseekApiKey.value = storedKey;
    if (deepseekRememberKey) {
      deepseekRememberKey.checked = true;
    }
  }

  deepseekRememberKey?.addEventListener("change", persistDeepSeekKey);
  deepseekApiKey?.addEventListener("blur", () => {
    if (deepseekRememberKey?.checked) {
      persistDeepSeekKey();
    }
  });

  deepseekQuery?.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      deepseekSearchForm.requestSubmit();
    }
  });

  deepseekSearchForm.addEventListener("submit", async (event) => {
    event.preventDefault();

    const query = deepseekQuery?.value.trim() ?? "";
    const apiKey = deepseekApiKey?.value.trim() ?? "";

    if (query.length < 2) {
      setDeepSeekStatus("请输入至少 2 个字符的问题。", "error");
      deepseekQuery?.focus();
      return;
    }

    if (!apiKey) {
      setDeepSeekStatus("请先填写 DeepSeek API Key。", "error");
      deepseekApiKey?.focus();
      return;
    }

    persistDeepSeekKey();
    setDeepSeekBusy(true);
    setDeepSeekStatus("正在调用 DeepSeek 联网搜索，请稍候…", "loading");

    if (deepseekResult) {
      deepseekResult.hidden = true;
    }

    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), DEEPSEEK_SEARCH_TIMEOUT);

    try {
      const response = await fetch(DEEPSEEK_SEARCH_ENDPOINT, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${apiKey}`,
        },
        body: JSON.stringify({
          model: DEEPSEEK_SEARCH_MODEL,
          thinking: { type: "disabled" },
          tools: [{ type: "deepseek_web_search" }],
          messages: [
            {
              role: "system",
              content:
                "你是面向 AI 行业学习者的搜索助手。问题涉及最新信息、新闻、价格、版本、产品发布、人物近况，或需要事实核实时，必须先联网搜索，再基于搜索结果回答。请使用中文回答，先给结论，再给关键事实和来源；使用纯文本，不要输出 Markdown 标题、加粗或代码块；信息不确定时要明确说明。",
            },
            { role: "user", content: query },
          ],
          stream: false,
        }),
        signal: controller.signal,
      });

      const payload = await readJsonResponse(response);

      if (!response.ok) {
        throw new Error(describeDeepSeekError(response.status, payload));
      }

      if (payload?.error) {
        throw new Error(payload.error.message || "DeepSeek 返回错误。");
      }

      if (payload?.choices?.[0]?.finish_reason === "content_filter") {
        throw new Error("回答被 DeepSeek 内容安全策略拦截，请调整问题后重试。");
      }

      renderDeepSeekResult(payload);
      setDeepSeekStatus("", "success");
    } catch (error) {
      if (error?.name === "AbortError") {
        setDeepSeekStatus("请求超时，请稍后重试。", "error");
      } else if (error instanceof TypeError) {
        setDeepSeekStatus("网络请求失败，请检查网络或 API Key 后重试。", "error");
      } else {
        setDeepSeekStatus(error?.message || "搜索失败，请稍后重试。", "error");
      }
    } finally {
      window.clearTimeout(timeoutId);
      setDeepSeekBusy(false);
    }
  });
};

const renderTagList = (items = [], className = "frontier-pill") =>
  items
    .map((item) => {
      const label = typeof item === "string" ? item : item.label;
      const tone = typeof item === "string" ? "neutral" : item.tone ?? "neutral";

      return `<span class="${className} is-${tone}">${label}</span>`;
    })
    .join("");

const renderFrontierHighlights = () => {
  const data = window.frontierHighlightsData;

  if (!highlightsRoot || !data) {
    return;
  }

  const themeCards = data.themes
    .map(
      (theme) => `
        <article class="frontier-card frontier-card-${theme.key} reveal">
          <div class="frontier-card-head">
            <div class="frontier-card-meta">
              <span class="frontier-card-tag">${theme.badge}</span>
              <span class="frontier-card-slash">${theme.shortLabel}</span>
            </div>
            <span class="frontier-card-count">${theme.count}</span>
          </div>
          <h3>${theme.title}</h3>
          <p class="frontier-card-copy">${theme.descriptionHtml}</p>
          <div class="frontier-keywords">
            ${renderTagList(theme.spotlight, "frontier-keyword")}
          </div>
          <div class="frontier-list">
            ${theme.items
              .map(
                (item) => `
                  <article class="frontier-item">
                    <span class="frontier-item-index">${item.index}</span>
                    <div class="frontier-item-body">
                      <span class="frontier-item-overline">${item.overline}</span>
                      <h4>${item.title}</h4>
                      <p>${item.summaryHtml}</p>
                      ${
                        item.resources?.length
                          ? `<div class="frontier-sub-links">
                              ${item.resources
                                .map(
                                  (resource) => `
                                    <a href="${resource.url}" target="_blank" rel="noreferrer">${resource.label}</a>
                                  `,
                                )
                                .join("")}
                            </div>`
                          : ""
                      }
                    </div>
                    <a class="frontier-link" href="${item.url}" target="_blank" rel="noreferrer">原文</a>
                  </article>
                `,
              )
              .join("")}
          </div>
        </article>
      `,
    )
    .join("");

  const benefitCards = data.benefits.items
    .map(
      (item) => `
        <article class="frontier-benefit-item">
          <strong>${item.title}</strong>
          <p>${item.text}</p>
        </article>
      `,
    )
    .join("");

  highlightsRoot.innerHTML = `
    <div class="section-heading reveal">
      <p class="eyebrow">${data.header.eyebrow}</p>
      <h2>${data.header.title}</h2>
      <p>${data.header.description}</p>
    </div>

    <div class="frontier-hero reveal">
      <div class="frontier-hero-copy">
        <span class="band-label">${data.hero.label}</span>
        <h3>${data.hero.titleHtml}</h3>
        <p>${data.hero.description}</p>
        <div class="frontier-pill-row">
          ${renderTagList(data.hero.pills)}
        </div>
      </div>
      <div class="frontier-summary">
        ${data.hero.metrics
          .map(
            (metric) => `
              <div class="frontier-summary-card">
                <span>${metric.label}</span>
                <strong>${metric.valueHtml}</strong>
              </div>
            `,
          )
          .join("")}
      </div>
    </div>

    <div class="frontier-grid">
      ${themeCards}
    </div>

    <div class="frontier-bottom">
      <div class="frontier-benefits reveal">
        <span class="band-label">${data.benefits.label}</span>
        <h3>${data.benefits.titleHtml}</h3>
        <div class="frontier-benefit-grid">
          ${benefitCards}
        </div>
      </div>

      <aside class="frontier-cta reveal">
        <span class="image-tag">${data.cta.label}</span>
        <h3>${data.cta.titleHtml}</h3>
        <p>${data.cta.description}</p>
        <div class="frontier-cta-pills">
          ${renderTagList(data.cta.bullets)}
        </div>
        <a class="button primary" href="${data.cta.buttonUrl}" target="_blank" rel="noreferrer">${data.cta.buttonText}</a>
        <p class="frontier-footnote">${data.cta.footnote}</p>
      </aside>
    </div>
  `;
};

renderFrontierHighlights();
renderGithubStars();
initDeepSeekSearch();

if (menuToggle && siteNav) {
  menuToggle.addEventListener("click", () => {
    const expanded = menuToggle.getAttribute("aria-expanded") === "true";
    menuToggle.setAttribute("aria-expanded", String(!expanded));
    siteNav.classList.toggle("is-open", !expanded);
  });

  siteNav.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => {
      menuToggle.setAttribute("aria-expanded", "false");
      siteNav.classList.remove("is-open");
    });
  });
}

if (footerYear) {
  footerYear.textContent = `© ${new Date().getFullYear()} 三年面试五年模拟`;
}

window.addEventListener(
  "scroll",
  () => {
    header?.classList.toggle("is-scrolled", window.scrollY > 10);
  },
  { passive: true },
);

const revealObserver = new IntersectionObserver(
  (entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("is-visible");
        revealObserver.unobserve(entry.target);
      }
    });
  },
  {
    threshold: 0.18,
    rootMargin: "0px 0px -40px 0px",
  },
);

document.querySelectorAll(".reveal").forEach((element) => revealObserver.observe(element));

if (particleField) {
  const particleCount = window.innerWidth < 780 ? 18 : 28;

  for (let index = 0; index < particleCount; index += 1) {
    const particle = document.createElement("span");
    particle.style.setProperty("--size", `${Math.random() * 3 + 1}px`);
    particle.style.setProperty("--top", `${Math.random() * 100}%`);
    particle.style.setProperty("--left", `${Math.random() * 100}%`);
    particle.style.setProperty("--duration", `${Math.random() * 8 + 10}s`);
    particle.style.setProperty("--delay", `${Math.random() * -12}s`);
    particle.style.setProperty("--drift-x", `${Math.random() * 40 - 20}px`);
    particleField.appendChild(particle);
  }
}
