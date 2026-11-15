import { transformWithOxc } from 'vite';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

export async function resolve(specifier, context, nextResolve) {
  try {
    return await nextResolve(specifier, context);
  } catch (err) {
    if (specifier.startsWith('.') || specifier.startsWith('/')) {
      const parentDir = context.parentURL ? path.dirname(fileURLToPath(context.parentURL)) : process.cwd();
      const resolvedPath = path.resolve(parentDir, specifier);
      for (const ext of ['.jsx', '.js', '.json']) {
        const withExt = resolvedPath + ext;
        if (fs.existsSync(withExt)) {
          return {
            url: pathToFileURL(withExt).href,
            shortCircuit: true
          };
        }
      }
    }
    throw err;
  }
}

export async function load(url, context, nextLoad) {
  if (url.endsWith('.css')) {
    return {
      format: 'module',
      shortCircuit: true,
      source: 'export default {};'
    };
  }
  if (url.endsWith('.jsx')) {
    const filePath = fileURLToPath(url);
    const rawSource = fs.readFileSync(filePath, 'utf8');
    const result = await transformWithOxc(rawSource, filePath);
    return {
      format: 'module',
      shortCircuit: true,
      source: result.code
    };
  }
  return nextLoad(url, context);
}
