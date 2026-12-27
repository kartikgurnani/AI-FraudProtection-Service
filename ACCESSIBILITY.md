# Accessibility

## Purpose and scope

AI Fraud Protection Service aims to make its user-facing experiences and supporting documentation usable by people with disabilities. This guidance applies to the service's dashboards, administrative interfaces, forms, alerts, API documentation, and other human-facing experiences.

The fraud-detection API is primarily machine-to-machine. Accessibility requirements apply to any human-facing interface built around it, including review queues, risk explanations, authentication flows, and operational dashboards.

This document describes the project's accessibility goals and contribution expectations. It is not a claim of certification or verified conformance.

## Accessibility target

- Target **WCAG 2.2 Level AA** for web user interfaces.
- Use semantic HTML and native controls before custom widgets.
- Support keyboard-only operation and visible focus.
- Support screen readers and text resizing / zoom.
- Do not communicate risk, status, or errors through color alone.

## Interface requirements

### Structure and navigation

- Use meaningful page titles, headings, landmarks, and a logical heading hierarchy.
- Provide a skip link for repeated navigation.
- Ensure interactive elements have accessible names and roles.
- Keep keyboard focus order logical; do not create keyboard traps.
- Make focus indicators clearly visible and not obscured by sticky content.

### Forms and validation

- Associate every input with a persistent visible label.
- Identify required fields in text, not color alone.
- Provide clear instructions and accessible error messages.
- Associate errors and help text programmatically with their fields.
- Preserve entered values when validation fails where safe to do so.
- Ensure authentication and fraud-review flows do not rely on inaccessible cognitive tests.

### Color, contrast, and motion

- Meet WCAG 2.2 AA contrast requirements for text and meaningful UI components.
- Pair color-coded fraud/risk states with text, icons, or patterns.
- Do not use color as the only indicator of severity, approval, rejection, or status.
- Respect reduced-motion preferences and avoid unnecessary animation or flashing.

### Dynamic fraud alerts and dashboards

- Announce important asynchronous status changes to assistive technologies without repeatedly interrupting users.
- Use appropriate live-region semantics for non-urgent updates; reserve assertive announcements for urgent, actionable errors.
- Present risk scores with a textual explanation and clear context; do not rely on charts, color, or visual position alone.
- Provide data tables or text summaries for charts and visual analytics.
- Ensure filters, pagination, dialogs, and review actions are keyboard accessible.

### API documentation and machine-readable errors

- Use descriptive headings, link text, and code examples.
- Document error codes and remediation in text.
- Keep examples free of real personal, payment, or transaction data.
- Ensure generated documentation themes and embedded API consoles are keyboard and screen-reader usable.

## Engineering and testing expectations

For changes to human-facing interfaces:

1. Test all workflows using only a keyboard.
2. Check focus visibility, order, and restoration after dialogs or route changes.
3. Test with at least one screen reader/browser combination where practical.
4. Run automated accessibility checks (for example, axe or an equivalent tool); automated checks do not replace manual testing.
5. Verify text and component contrast, zoom/reflow, labels, and error announcements.
6. Include accessibility regression tests for reusable components and critical flows.

Accessibility checks should be included in pull requests whenever a change affects a user-facing experience. Record known limitations and follow-up work in the pull request.

## Reporting an accessibility issue

Please open a GitHub issue describing the affected page or workflow, the steps to reproduce the barrier, the expected behavior, and the assistive technology / browser combination if known. Do not include personal, financial, authentication, or live transaction data.

For a security-sensitive report, follow the private reporting instructions in [SECURITY.md](SECURITY.md) instead of posting exploit details publicly.

## Continuous improvement

Accessibility is an ongoing engineering responsibility. Review this document as the product, interfaces, and applicable standards evolve. Do not describe the service as WCAG-conformant until the relevant scope has been evaluated and evidence supports that claim.
