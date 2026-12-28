import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'PromptSmith — Iterative Prompt Studio',
  description:
    'Turn rough ideas into sharp, structured prompts through an iterative Q&A loop.',
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="bg-slate-950 text-slate-100 antialiased selection:bg-amber-500/30 selection:text-amber-200">
        {children}
      </body>
    </html>
  );
}
