export const ESSAY_CATEGORY = '随笔';

/** OWASP's current recommendation for PBKDF2-HMAC-SHA256. */
export const ESSAY_PBKDF2_ITERATIONS = 600_000;

export interface EssayCipher {
  salt: string;
  iv: string;
  ciphertext: string;
  iterations: number;
}

let warned = false;

export function readEssayPassword(): string | undefined {
  const value = process.env.ESSAY_PASSWORD;
  if (typeof value !== 'string' || value.length === 0) return undefined;
  return value;
}

export function warnMissingEssayPassword(): void {
  if (warned) return;
  warned = true;
  console.warn(
    '[essay-lock] ESSAY_PASSWORD is unset. Essay posts are published as locked placeholders: no ciphertext and no plaintext body.',
  );
}

function bytesToBase64(bytes: Uint8Array): string {
  return Buffer.from(bytes).toString('base64');
}

/** AES-GCM, key from PBKDF2(password, random salt). Returns only public parameters and ciphertext. */
export async function encryptEssayHtml(html: string, password: string): Promise<EssayCipher> {
  const salt = crypto.getRandomValues(new Uint8Array(16));
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const keyMaterial = await crypto.subtle.importKey(
    'raw',
    new TextEncoder().encode(password),
    'PBKDF2',
    false,
    ['deriveKey'],
  );
  const key = await crypto.subtle.deriveKey(
    { name: 'PBKDF2', salt, iterations: ESSAY_PBKDF2_ITERATIONS, hash: 'SHA-256' },
    keyMaterial,
    { name: 'AES-GCM', length: 256 },
    false,
    ['encrypt'],
  );
  const encrypted = await crypto.subtle.encrypt(
    { name: 'AES-GCM', iv },
    key,
    new TextEncoder().encode(html),
  );
  return {
    salt: bytesToBase64(salt),
    iv: bytesToBase64(iv),
    ciphertext: bytesToBase64(new Uint8Array(encrypted)),
    iterations: ESSAY_PBKDF2_ITERATIONS,
  };
}
