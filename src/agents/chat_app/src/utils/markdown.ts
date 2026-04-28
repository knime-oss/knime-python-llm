import DOMPurify from "dompurify";
import type { Config as DOMPurifyConfig } from "dompurify";
import markdownit from "markdown-it";
import markdownItTable from "markdown-it-multimd-table";

import { navigatorUtils } from "@knime/utils";

const MAX_URL_DISPLAY_LENGTH = 50;

const md = markdownit({
  html: false,
  linkify: true,
  typographer: true,
  breaks: true,
}).use(markdownItTable);

// Overwrites md.validateLink to make it more restrictive by only allowing http(s) links.
// Local links are blocked as they can lock the AP in a full-size chat window.
// Same-origin links are blocked to avoid links to internal knime packages, which can
// lock the AP in a "no resource found" error screen.
const defaultValidateLink = md.validateLink.bind(md);
md.validateLink = (url: string) => {
  if (!defaultValidateLink(url)) {
    return false;
  }
  const str = url.trim().toLowerCase();
  if (!/^https?:\/\//i.test(str)) {
    return false;
  }
  try {
    const urlObj = new URL(str);
    if (urlObj.origin === window.location.origin) {
      return false;
    }
  } catch {
    return false;
  }
  return true;
};

const purify = DOMPurify();

purify.addHook("afterSanitizeAttributes", (node) => {
  if (node.tagName !== "A") {
    return;
  }
  const href = node.getAttribute("href");
  if (!href) {
    return;
  }
  const displayUrl =
    href.length > MAX_URL_DISPLAY_LENGTH
      ? `${href.slice(0, MAX_URL_DISPLAY_LENGTH)}...`
      : href;
  const action = navigatorUtils.isMac() ? "Cmd" : "Ctrl";
  // Open links in a new tab; rel="noopener noreferrer" prevents the new page
  // from accessing window.opener (tabnabbing) and leaking the referrer URL.
  node.setAttribute("target", "_blank");
  node.setAttribute("rel", "noopener noreferrer");
  node.setAttribute("title", `${displayUrl}\n${action} + Click to open link`);
});

const sanitizationConfigBase: DOMPurifyConfig = {
  ALLOWED_TAGS: [
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "p",
    "strong",
    "b",
    "i",
    "em",
    "blockquote",
    "ul",
    "ol",
    "li",
    "code",
    "pre",
    "table",
    "thead",
    "tbody",
    "tr",
    "th",
    "td",
  ],
  ALLOWED_ATTR: [],
};

export const renderMarkdown = (src: string, allowLinks: boolean = false) => {
  const sanitizationConfig = { ...sanitizationConfigBase };
  if (allowLinks) {
    sanitizationConfig.ALLOWED_TAGS = [
      ...(sanitizationConfig.ALLOWED_TAGS ?? []),
      "a",
    ];
    sanitizationConfig.ALLOWED_ATTR = [
      ...(sanitizationConfig.ALLOWED_ATTR ?? []),
      "href",
    ];
  }
  return purify.sanitize(md.render(src), sanitizationConfig);
};
