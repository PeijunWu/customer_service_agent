import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = { title: "Loopp Support", description: "Customer support agent with chat and voice" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
