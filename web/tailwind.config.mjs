import typography from '@tailwindcss/typography';

/** @type {import('tailwindcss').Config} */
export default {
  content: [
    './src/**/*.{astro,html,js,jsx,md,mdx,svelte,ts,tsx,vue}',
  ],
  theme: {
    extend: {
      colors: {
        popgen: {
          dark: '#0f172a',
          panel: '#1e293b',
          accent: '#3b82f6',
          highlight: '#60a5fa',
          text: '#f1f5f9',
          muted: '#94a3b8',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'monospace'],
      },
      typography: (theme) => ({
        DEFAULT: {
          css: {
            color: theme('colors.popgen.text'),
            maxWidth: 'none',
            lineHeight: '1.75',
            p: {
              color: theme('colors.popgen.text'),
              marginTop: '1.25em',
              marginBottom: '1.25em',
              lineHeight: '1.75',
            },
            a: {
              color: theme('colors.popgen.accent'),
              textDecoration: 'none',
              fontWeight: '500',
              '&:hover': {
                color: theme('colors.popgen.highlight'),
                textDecoration: 'underline',
              },
            },
            strong: {
              color: theme('colors.white'),
              fontWeight: '600',
            },
            h1: {
              color: theme('colors.white'),
              fontWeight: '700',
              fontSize: '2.25em',
              marginTop: '0',
              marginBottom: '0.5em',
              lineHeight: '1.2',
              letterSpacing: '-0.025em',
            },
            h2: {
              color: theme('colors.white'),
              fontWeight: '600',
              fontSize: '1.75em',
              marginTop: '1.75em',
              marginBottom: '0.75em',
              lineHeight: '1.3',
              letterSpacing: '-0.025em',
            },
            h3: {
              color: theme('colors.white'),
              fontWeight: '600',
              fontSize: '1.375em',
              marginTop: '1.5em',
              marginBottom: '0.5em',
              lineHeight: '1.4',
            },
            h4: {
              color: theme('colors.white'),
              fontWeight: '600',
              fontSize: '1.125em',
              marginTop: '1.25em',
              marginBottom: '0.5em',
              lineHeight: '1.4',
            },
            code: {
              color: theme('colors.popgen.highlight'),
              backgroundColor: theme('colors.slate.800'),
              borderRadius: theme('borderRadius.md'),
              padding: '0.125rem 0.375rem',
              fontSize: '0.875em',
              fontWeight: '400',
            },
            'code::before': {
              content: '""',
            },
            'code::after': {
              content: '""',
            },
            pre: {
              backgroundColor: theme('colors.slate.900'),
              border: `1px solid ${theme('colors.slate.700')}`,
              borderRadius: theme('borderRadius.lg'),
              padding: '1.25rem',
              overflowX: 'auto',
              fontSize: '0.875em',
              lineHeight: '1.7',
            },
            'pre code': {
              backgroundColor: 'transparent',
              padding: '0',
              fontSize: 'inherit',
              color: 'inherit',
            },
            blockquote: {
              borderLeftWidth: '4px',
              borderLeftColor: theme('colors.popgen.accent'),
              backgroundColor: 'rgba(30, 41, 59, 0.5)',
              padding: '1rem 1.25rem',
              borderRadius: `0 ${theme('borderRadius.lg')} ${theme('borderRadius.lg')} 0`,
              color: theme('colors.popgen.text'),
              fontStyle: 'italic',
              marginTop: '1.5em',
              marginBottom: '1.5em',
            },
            'blockquote p': {
              marginTop: '0',
              marginBottom: '0',
            },
            hr: {
              borderColor: theme('colors.slate.700'),
              marginTop: '2em',
              marginBottom: '2em',
            },
            ul: {
              marginTop: '1.25em',
              marginBottom: '1.25em',
              paddingLeft: '1.5em',
            },
            ol: {
              marginTop: '1.25em',
              marginBottom: '1.25em',
              paddingLeft: '1.5em',
            },
            li: {
              marginTop: '0.5em',
              marginBottom: '0.5em',
              color: theme('colors.popgen.text'),
            },
            'ul > li': {
              listStyleType: 'disc',
              '&::marker': {
                color: theme('colors.popgen.accent'),
              },
            },
            'ol > li': {
              listStyleType: 'decimal',
              '&::marker': {
                color: theme('colors.popgen.accent'),
              },
            },
            img: {
              borderRadius: theme('borderRadius.lg'),
              marginTop: '1.5em',
              marginBottom: '1.5em',
            },
            table: {
              width: '100%',
              marginTop: '1.5em',
              marginBottom: '1.5em',
              borderCollapse: 'collapse',
              fontSize: '0.875em',
            },
            thead: {
              borderBottomWidth: '2px',
              borderBottomColor: theme('colors.slate.700'),
            },
            'thead th': {
              color: theme('colors.white'),
              fontWeight: '600',
              paddingBottom: '0.75em',
              paddingLeft: '0.75em',
              paddingRight: '0.75em',
              textAlign: 'left',
            },
            'tbody tr': {
              borderBottomWidth: '1px',
              borderBottomColor: theme('colors.slate.800'),
            },
            'tbody td': {
              paddingTop: '0.75em',
              paddingBottom: '0.75em',
              paddingLeft: '0.75em',
              paddingRight: '0.75em',
              color: theme('colors.popgen.text'),
            },
          },
        },
      }),
    },
  },
  plugins: [
    typography,
  ],
};
