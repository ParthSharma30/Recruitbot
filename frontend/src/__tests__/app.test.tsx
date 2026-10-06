import { render, screen } from "@testing-library/react";
import { vi } from "vitest";
import App from "../App";

describe("App shell", () => {
  it("always shows the Llama 3 attribution in the footer", () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ cloud_available: false, study: {} }))));
    render(<App />);
    expect(screen.getByTestId("llama-attribution")).toHaveTextContent("Built with Meta Llama 3");
    vi.unstubAllGlobals();
  });
});
