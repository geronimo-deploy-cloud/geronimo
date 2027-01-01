import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

const apiUrl: string = import.meta.env.VITE_API_URL || "";

function App() {
  return (
    <main>
      <h1>{{name}}</h1>
      <p>{apiUrl ? `API endpoint: ${apiUrl}` : "API endpoint not configured."}</p>
    </main>
  );
}

const rootElement = document.getElementById("root");
if (rootElement) {
  createRoot(rootElement).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}
