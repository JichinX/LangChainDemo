const { test, expect } = require("@playwright/test");

const baseURL = process.env.FRONTEND_BASE_URL || "http://127.0.0.1:8882";

test.use({
  baseURL,
  channel: "chrome",
  viewport: { width: 1440, height: 920 },
  screenshot: "only-on-failure",
});

test("harness layout collapses both sidebars", async ({ page }) => {
  await page.goto("/ui");
  await expect(page.locator(".brand strong")).toHaveText("Deep Agent Harness");
  await expect(page.locator("#history-sidebar")).toBeVisible();
  await expect(page.locator(".chat-pane")).toBeVisible();
  await expect(page.locator("#workspace-sidebar")).toBeVisible();

  await page.screenshot({ path: "/private/tmp/agent-harness-layout.png", fullPage: true });

  await page.locator("#toggle-history").click();
  await expect(page.locator("body")).toHaveClass(/history-collapsed/);
  await page.locator("#toggle-history").click();
  await expect(page.locator("body")).not.toHaveClass(/history-collapsed/);

  await page.locator("#toggle-workspace").click();
  await expect(page.locator("body")).toHaveClass(/workspace-collapsed/);
  await page.locator("#toggle-workspace").click();
  await expect(page.locator("body")).not.toHaveClass(/workspace-collapsed/);

  await page.locator("#toggle-options").click();
  await expect(page.locator("#advanced-composer")).toBeVisible();
  await expect(page.locator("#inputs-json")).toBeVisible();
});

test("user can run, approve, inspect trace, fork and score", async ({ page }) => {
  await page.goto("/ui");
  await page.locator("#scenario-select").selectOption("research");
  await page.locator("#execution-mode").selectOption("replay");
  await page.locator("#start-run").click();

  await expect(page.locator("#run-status")).toHaveText("等待审批", { timeout: 15000 });
  await expect(page.locator("#empty-state")).toBeHidden();
  await expect(page.locator("#run-panel")).toBeVisible();
  await expect(page.locator("#task-input")).toBeDisabled();
  await expect(page.locator("#chat-messages .message.user")).toContainText(
    "解释 LangGraph",
  );
  await expect(page.locator("#approval-card")).toBeVisible();
  await page.locator("#approve-run").click();

  await expect(page.locator("#run-status")).toHaveText("已完成", { timeout: 15000 });
  await expect(page.locator("#task-input")).toBeEnabled();
  await expect(page.locator("#chat-messages .message.assistant").last()).not.toBeEmpty();
  await expect(page.locator("#chat-messages .markdown h1")).toContainText("研究草稿");
  const completedRunId = await page.locator("#run-id-label").innerText();
  await page.screenshot({ path: "/private/tmp/agent-harness-completed.png", fullPage: true });

  await page.locator("#artifact-list .file-item").first().click();
  await expect(page.locator("#workspace-preview")).toContainText("研究草稿");

  await page.locator('[data-workspace-tab="trace"]').click();
  await expect(page.locator("#event-list li").first()).not.toHaveClass("empty-copy");
  await expect(page.locator("#live-events")).toContainText(/tool|model|token/i);
  await expect(page.locator("#trace-list")).not.toBeEmpty();

  await page.locator('[data-workspace-tab="checkpoints"]').click();
  await expect(page.locator(".checkpoint-item")).not.toHaveCount(0);
  page.on("dialog", (dialog) => dialog.accept());
  await page.getByRole("button", { name: "Fork" }).first().click();
  await expect(page.locator("#run-id-label")).not.toHaveText(completedRunId);

  await page.locator("#open-labs").click();
  await expect(page.locator("#score-summary")).toContainText("15/15");
  await page.screenshot({ path: "/private/tmp/agent-harness-labs.png", fullPage: true });

  await page.locator('[data-lab-tab="faults"]').click();
  await page.getByRole("button", { name: "模型超时" }).click();
  await expect(page.locator("#fault-result")).toContainText('"passed": true', {
    timeout: 15000,
  });
  await page.getByRole("button", { name: "文件外部修改" }).click();
  await expect(page.locator("#fault-result")).toContainText('"fault": "file_modified"', {
    timeout: 15000,
  });

  await page.locator("#close-labs").click();
  await page.locator('[data-workspace-tab="files"]').click();
  await page.locator("#refresh-files").click();
  await page.getByRole("button", { name: /fault-lab\/keep\.py/ }).click();
  await expect(page.locator("#workspace-preview")).toContainText("external content");

  await page.screenshot({ path: "/private/tmp/agent-harness-fault-lab.png", fullPage: true });
});

test("failed run exposes recovery actions", async ({ page }) => {
  await page.goto("/ui");
  await page.locator("#scenario-select").selectOption("research");
  await page.locator("#execution-mode").selectOption("replay");
  await page.locator("#toggle-options").click();
  await page.locator("#max-steps").fill("2");
  await page.locator("#start-run").click();

  await expect(page.locator("#run-status")).toHaveText("失败", { timeout: 15000 });
  await expect(page.getByRole("button", { name: "使用原参数重试" })).toBeVisible();
  await page.getByRole("button", { name: "查看 Checkpoints" }).click();
  await expect(page.locator('[data-workspace-tab="checkpoints"]')).toHaveClass(/active/);
});

test("short viewport keeps composer visible and streams answer", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 560 });
  await page.goto("/ui");
  await page.locator("#scenario-select").selectOption("multi_agent");
  await page.locator("#execution-mode").selectOption("replay");
  await page.locator("#start-run").click();
  await expect(page.locator("#run-status")).toHaveText("等待审批", { timeout: 15000 });
  await page.locator("#approve-run").click();

  await expect(page.locator(".streaming-message")).toBeVisible({ timeout: 15000 });
  const layout = await page.evaluate(() => {
    const composer = document.querySelector(".composer").getBoundingClientRect();
    const scroll = document.querySelector("#chat-scroll");
    return {
      composerBottom: composer.bottom,
      viewport: window.innerHeight,
      bodyScrollHeight: document.documentElement.scrollHeight,
      overflowY: getComputedStyle(scroll).overflowY,
      scrollHeight: scroll.scrollHeight,
      clientHeight: scroll.clientHeight,
    };
  });
  expect(layout.composerBottom).toBeLessThanOrEqual(layout.viewport + 1);
  expect(layout.bodyScrollHeight).toBeLessThanOrEqual(layout.viewport + 1);
  expect(layout.overflowY).toBe("auto");
  await expect(page.locator("#chat-messages .markdown")).toBeVisible({ timeout: 15000 });
  const scrollable = await page.locator("#chat-scroll").evaluate((element) => ({
    scrollHeight: element.scrollHeight,
    clientHeight: element.clientHeight,
  }));
  expect(scrollable.scrollHeight).toBeGreaterThan(scrollable.clientHeight);
  await page.screenshot({
    path: "/private/tmp/agent-harness-short-viewport.png",
    fullPage: true,
  });
});

test("mobile layout exposes collapsible sidebars", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/ui");
  await expect(page.locator("body")).toHaveClass(/history-collapsed/);
  await expect(page.locator("body")).toHaveClass(/workspace-collapsed/);

  await page.locator("#toggle-history").click();
  await expect(page.locator("body")).not.toHaveClass(/history-collapsed/);
  await expect(page.locator("#history-sidebar")).toBeVisible();

  await page.locator("#toggle-workspace").click();
  await expect(page.locator("body")).not.toHaveClass(/workspace-collapsed/);
  await expect(page.locator("body")).toHaveClass(/history-collapsed/);
  await expect(page.locator("#workspace-sidebar")).toBeVisible();
  await page.waitForTimeout(250);
  await page.screenshot({ path: "/private/tmp/agent-harness-mobile.png", fullPage: true });
});
