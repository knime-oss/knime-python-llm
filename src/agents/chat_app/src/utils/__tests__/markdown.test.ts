import { describe, expect, it } from "vitest";

import { renderMarkdown } from "../markdown";

// Utility to check presence of tags
const includesTag = (html: string, tag: string) =>
  new RegExp(`<${tag}[\\s>]`, "i").test(html);

describe("renderMarkdown", () => {
  it("renders basic Markdown to HTML", () => {
    const input = "# Hello World";

    const result = renderMarkdown(input);

    expect(result).toContain("<h1>");
    expect(result).toContain("Hello World");
  });

  it("sanitizes disallowed tags", () => {
    const dirty = '<script>alert("XSS")</script><p>Text</p>';

    const result = renderMarkdown(dirty);

    expect(result).not.toContain("<script>");
    expect(result).toContain("Text");
  });

  it("retains allowed tags", () => {
    const input = "**bold**\n\n- item 1\n- item 2";

    const result = renderMarkdown(input);

    expect(includesTag(result, "strong")).toBe(true);
    expect(includesTag(result, "ul")).toBe(true);
    expect(includesTag(result, "li")).toBe(true);
  });

  it("removes disallowed attributes", () => {
    const input = '<p onclick="evil()">Click me</p>';

    const result = renderMarkdown(input);

    expect(result).not.toMatch(/<[^>]+onclick=/i);
    expect(result).toContain("Click me");
  });

  it("removes disallowed style attributes", () => {
    const input = '<p style="color:red;">Red text</p>';

    const result = renderMarkdown(input);

    expect(result).not.toMatch(/<[^>]+style=/i);
    expect(result).toContain("Red text");
  });

  it("escapes inline code", () => {
    const input = "`<script>`";

    const result = renderMarkdown(input);

    expect(result).toContain("&lt;script&gt;");
    expect(includesTag(result, "code")).toBe(true);
  });

  describe("links", () => {
    const linkInput = "[KNIME](https://www.knime.com)";

    it("renders links when allowLinks is true", () => {
      const result = renderMarkdown(linkInput, true);

      expect(includesTag(result, "a")).toBe(true);
      expect(result).toContain('href="https://www.knime.com"');
      expect(result).toContain("KNIME");
    });

    it("does not render links when allowLinks is false", () => {
      const result = renderMarkdown(linkInput, false);

      expect(includesTag(result, "a")).toBe(false);
      expect(result).not.toContain('href="https://www.knime.com"');
      expect(result).toContain("KNIME");
    });

    it("injects security attributes into links", () => {
      const result = renderMarkdown(linkInput, true);

      expect(result).toContain('target="_blank"');
      expect(result).toContain('rel="noopener noreferrer"');
    });

    it("automatically linkifies URLs", () => {
      const input = "Check out https://www.knime.com";
      const result = renderMarkdown(input, true);

      expect(includesTag(result, "a")).toBe(true);
      expect(result).toContain('href="https://www.knime.com"');
    });

    it("sanitizes same-origin links", () => {
      const origin = window.location.origin;
      const input = `[Internal](${origin}/some/internal/path)`;
      const result = renderMarkdown(input, true);

      expect(result).not.toContain(`href="${origin}`);
      expect(result).toContain("Internal");
    });

    it("sanitizes dangerous protocols in markdown links", () => {
      const input = '[Click](javascript:alert("XSS"))';
      const result = renderMarkdown(input, true);

      expect(result).not.toContain('href="javascript:');
    });

    it("sanitizes dangerous protocols in raw HTML links", () => {
      const input = "<a href=\"javascript:alert('XSS')\">Click</a>";
      const result = renderMarkdown(input, true);

      expect(result).not.toContain('href="javascript:');
      expect(result).not.toContain("<a");
      expect(result).toContain("Click");
    });

    it("injects title attribute with URL and instruction", () => {
      const result = renderMarkdown(linkInput, true);

      expect(result).toContain("https://www.knime.com");
      expect(result).toMatch(/Click to open link/);
    });

    it("truncates long URLs in the title", () => {
      const longUrl = `https://www.knime.com/${"a".repeat(60)}`;
      const input = `[link](${longUrl})`;
      const result = renderMarkdown(input, true);

      expect(result).toContain(`${longUrl.slice(0, 50)}...`);
    });

    it("blocks explicit mailto links", () => {
      const input = "[Contact](mailto:support@example.com)";
      const result = renderMarkdown(input, true);

      expect(includesTag(result, "a")).toBe(false);
      expect(result).not.toContain('href="');
      expect(result).toContain("Contact");
    });

    it("blocks bare email addresses in links", () => {
      const input = "[mailing](test.test@gmail.com)";
      const result = renderMarkdown(input, true);

      expect(includesTag(result, "a")).toBe(false);
      expect(result).not.toContain('href="');
      expect(result).toContain("mailing");
    });
  });
});
