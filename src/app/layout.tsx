import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Identity & Voice Screening",
  description:
    "Fake Identity Document & Voice-Cloning Detection web application with Document, Audio, Combined, and Personal Photo screening modules.",
  openGraph: {
    title: "Identity & Voice Screening",
    description:
      "Fake Identity Document & Voice-Cloning Detection web application with Document, Audio, Combined, and Personal Photo screening modules.",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
