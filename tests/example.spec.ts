import { test, expect } from '@playwright/test';

test('home page loads locally', async ({ page }) => {
  await page.goto('/');
  await expect(page).toHaveTitle(/Simultaneous Predictive AI Launcher/);
});

test('main navigation renders locally', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('#nav-models')).toBeVisible();
  await expect(page.locator('#nav-datasets')).toBeVisible();
});
