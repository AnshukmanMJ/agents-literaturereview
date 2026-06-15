import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Literature Review Agent",
  description: "Multi-agent scientific literature review with RAG and conflict detection.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
