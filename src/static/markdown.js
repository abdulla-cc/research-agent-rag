// Small Markdown renderer for model answers.
//
// parse() returns a plain tree and render() builds DOM nodes from it. Nothing
// is ever passed to innerHTML, so HTML in an answer (PDF text can steer the
// model) shows up as literal text. Links are reduced to their label.

const INLINE = /(`+)(.+?)\1|\*\*(.+?)\*\*|__(.+?)__|\*([^\s*](?:[^*]*[^\s*])?)\*|\[Source (\d+)\]|\[([^\]]+)\]\((?:[^()\s]*)\)|<br\s*\/?>/i;

export function parseInline(text) {
  const out = [];
  let rest = text;
  for (let m = INLINE.exec(rest); m; m = INLINE.exec(rest)) {
    // a no-break space keeps a citation on the same line as the word it follows
    if (m.index) out.push(m[6] ? rest.slice(0, m.index).replace(/\s+$/, '\u00a0') : rest.slice(0, m.index));
    if (m[2] !== undefined) out.push({ tag: 'code', children: [m[2]] });
    else if (m[3] ?? m[4]) out.push({ tag: 'strong', children: parseInline(m[3] ?? m[4]) });
    else if (m[5]) out.push({ tag: 'em', children: parseInline(m[5]) });
    else if (m[6]) out.push({ cite: Number(m[6]) });
    else if (m[7]) out.push(...parseInline(m[7]));
    else out.push({ tag: 'br', children: [] });
    rest = rest.slice(m.index + m[0].length);
  }
  if (rest) out.push(rest);
  return out;
}

const ITEM = /^(\s*)([-*+•]|\d+[.)])\s+(.*)$/;
const DIVIDER = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;
const HEADING = /^#{1,6}\s+(.*?)\s*#*$/;
const RULE = /^\s*([-*_])(\s*\1){2,}\s*$/;

const cells = (line) => line.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());

function parseList(lines, start) {
  const indent = ITEM.exec(lines[start])[1].length;
  const ordered = /\d/.test(ITEM.exec(lines[start])[2]);
  const list = { tag: ordered ? 'ol' : 'ul', children: [] };
  let i = start;
  while (i < lines.length) {
    const m = ITEM.exec(lines[i]);
    if (!m) {
      // an indented line continues the current item; a blank line may separate items
      if (lines[i].trim() && /^\s/.test(lines[i])) {
        list.children.at(-1).children.push(' ', ...parseInline(lines[i].trim()));
        i++;
      } else if (!lines[i].trim() && ITEM.test(lines[i + 1] ?? '')) i++;
      else break;
    } else if (m[1].length > indent + 1) {
      const [nested, next] = parseList(lines, i);
      list.children.at(-1).children.push(nested);
      i = next;
    } else if (m[1].length < indent - 1 || /\d/.test(m[2]) !== ordered) break;
    else {
      list.children.push({ tag: 'li', children: parseInline(m[3]) });
      i++;
    }
  }
  return [list, i];
}

export function parse(markdown) {
  const lines = markdown.replace(/\r/g, '').split('\n');
  const blocks = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    if (/^\s*```/.test(line)) {
      const code = [];
      for (i++; i < lines.length && !/^\s*```/.test(lines[i]); i++) code.push(lines[i]);
      i++;
      blocks.push({ tag: 'pre', children: [{ tag: 'code', children: [code.join('\n')] }] });
    } else if (HEADING.test(line)) {
      blocks.push({ tag: 'h3', children: parseInline(HEADING.exec(line)[1]) });
      i++;
    } else if (line.includes('|') && DIVIDER.test(lines[i + 1] ?? '')) {
      const head = cells(line);
      const row = (tag, values) => ({
        tag: 'tr',
        // pad short rows and fold overflow into the last cell, so no text is lost
        children: head.map((_, c) => ({
          tag,
          children: parseInline(c === head.length - 1 ? values.slice(c).join(' ') : values[c] ?? ''),
        })),
      });
      const body = [];
      for (i += 2; i < lines.length && lines[i].includes('|'); i++) body.push(row('td', cells(lines[i])));
      blocks.push({ tag: 'table', children: [
        { tag: 'thead', children: [row('th', head)] }, { tag: 'tbody', children: body }] });
    } else if (RULE.test(line)) {
      i++;
    } else if (ITEM.test(line)) {
      const [list, next] = parseList(lines, i);
      blocks.push(list);
      i = next;
    } else {
      const quote = /^\s*>/.test(line);
      const text = [];
      do text.push(lines[i++].replace(/^\s*>\s?/, '').trim());
      while (i < lines.length && lines[i].trim() && !ITEM.test(lines[i]) && !HEADING.test(lines[i])
        && !/^\s*```/.test(lines[i]) && !DIVIDER.test(lines[i + 1] ?? ''));
      const paragraph = { tag: 'p', children: parseInline(text.join(' ')) };
      blocks.push(quote ? { tag: 'blockquote', children: [paragraph] } : paragraph);
    }
  }
  return blocks;
}

// makeCitation(number) returns the DOM node to use for [Source number].
export function render(markdown, makeCitation) {
  const build = (node) => {
    if (typeof node === 'string') return document.createTextNode(node);
    if (node.cite !== undefined) return makeCitation(node.cite);
    const el = document.createElement(node.tag);
    el.append(...node.children.map(build));
    if (node.tag !== 'table') return el;
    const scroller = document.createElement('div');
    scroller.className = 'table-scroll';
    scroller.tabIndex = 0;
    scroller.append(el);
    return scroller;
  };
  const fragment = document.createDocumentFragment();
  fragment.append(...parse(markdown).map(build));
  return fragment;
}
