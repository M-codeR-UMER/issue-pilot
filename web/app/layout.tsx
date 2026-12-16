import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Issue Pilot | Basic RNN vs LSTM GitHub Issue Classifier",
  description:
    "Interactive browser inference and controlled benchmark comparing a Basic RNN and an LSTM trained from scratch in PyTorch on self-collected GitHub issues.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-950 text-slate-100 antialiased selection:bg-sky-500/30 selection:text-sky-100">
        {children}
      </body>
    </html>
  );
}
