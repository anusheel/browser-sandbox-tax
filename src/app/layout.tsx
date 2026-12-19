import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "browser-sandbox-tax — WebGPU & Native C++ .dylib vs Web 4-App Showdown",
  description:
    "Same-machine 5-way benchmark running Conway's Game of Life, a 1M-row spreadsheet, live Sobel video, and a 100K telemetry scope simultaneously across Next.js 15, Expo Exact, Rust Wasm SIMD128, zero-install WebGPU WGSL, and a dlopen() Native C++ .dylib (Apple Metal + NEON).",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${inter.variable} ${jetbrainsMono.variable}`}>
      <body className="bg-white text-[#0D0D0D] antialiased selection:bg-[#10A37F]/20">
        {children}
      </body>
    </html>
  );
}
