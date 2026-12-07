-- Pandoc Lua filter of training/docs/paper/build.py.
--
-- Every Markdown table becomes a captioned, numbered table. The first
-- TABSIL_PAPER_WHOLE_TABLES tables (those of the main body) are floats that are never broken.
-- The others stand where the text has them (`longtable` when the columns fit side by side,
-- `xltabular` with wrapped columns when not): a short one starts only where all of it fits on
-- the page, a taller one may break after its first row.
-- Code spans, and words with an underscore (dataset names and the like), are set in the
-- monospaced font with places where a line may break.
-- The captions come, in order, from the file named by TABSIL_PAPER_CAPTIONS.

local captions = dofile(os.getenv('TABSIL_PAPER_CAPTIONS'))
local whole = tonumber(os.getenv('TABSIL_PAPER_WHOLE_TABLES') or '0')
local count = 0

-- characters of one text line at each font size (10pt article, 160 mm text width), a little low
local CAPACITY = { small = 98, footnotesize = 112, scriptsize = 128 }
local SHORT = 10       -- a column whose longest cell has at most this many characters is not wrapped
local FIRST_SHORT = 22 -- the same for the first column, which holds the row labels
local KEEP_LINES = 8   -- a table of at most this many text lines starts only where all of it fits
local LINE = { small = 12.3, footnotesize = 10.7, scriptsize = 9.0 } -- points per table line

local function esc(s)
  s = s:gsub('\\', '\1')
  s = s:gsub('([{}])', '\\%1')
  s = s:gsub('([#$%%&_])', '\\%1')
  s = s:gsub('~', '\\textasciitilde{}')
  s = s:gsub('%^', '\\textasciicircum{}')
  s = s:gsub('\1', '\\textbackslash{}')
  return s
end

-- monospaced, with break points after / _ . = : @, at hyphens inside longer names and in camelCase
local function code_latex(text)
  local s = esc(text)
  s = s:gsub('(%l)(%u)', '%1\\allowbreak{}%2')
  s = s:gsub('/', '/\\allowbreak{}')
  s = s:gsub('\\_', '\\_\\allowbreak{}')
  s = s:gsub('%.(%w)', '.\\allowbreak{}%1')
  s = s:gsub('([=:@])', '%1\\allowbreak{}')
  s = s:gsub('(%w%w%w)%-(%w%w%w)', '%1-\\allowbreak{}%2')
  return '\\code{' .. s .. '}'
end

local function Code(el)
  return pandoc.RawInline('latex', code_latex(el.text))
end

-- a word with an underscore is an identifier: the identifier part goes into the code font
local function Str(el)
  local text = el.text
  if not text:find('_', 1, true) then return nil end
  local s, e = text:find('[%w_][%w_%.%-]*_[%w_%.%-]*[%w_]')
  if not s then return pandoc.RawInline('latex', esc(text)) end
  return pandoc.RawInline('latex', esc(text:sub(1, s - 1)) .. code_latex(text:sub(s, e)) .. esc(text:sub(e + 1)))
end

local inline_filter = { Code = Code, Str = Str }

-- an estimate of how many characters an inline sequence takes on the page, and of its longest
-- part that cannot be broken
local function ilen(inlines)
  local n, word, longest = 0, 0, 0
  local function close() if word > longest then longest = word end; word = 0 end
  for _, x in ipairs(inlines) do
    local t = x.t
    if t == 'Str' then
      local l = utf8.len(x.text) or #x.text
      if x.text:find('_', 1, true) then
        n = n + math.ceil(l * 1.05); close()
      else
        n = n + l; word = word + l
      end
    elseif t == 'Space' or t == 'SoftBreak' then
      n = n + 1; close()
    elseif t == 'Code' then
      n = n + math.ceil((utf8.len(x.text) or #x.text) * 1.05); close()
    elseif t == 'Math' then
      local s = x.text:gsub('\\%a+', 'x'):gsub('[{}_^%s]', '')
      local l = math.ceil((utf8.len(s) or #s) * 1.5)
      n = n + l; word = word + l
    elseif t == 'Strong' or t == 'Emph' or t == 'Quoted' or t == 'Span' then
      local m, w = ilen(x.content)
      n = n + m + (t == 'Quoted' and 2 or 0)
      if w > longest then longest = w end
    end
  end
  close()
  return n, longest
end

local function cell_len(cell)
  local n, longest = 0, 0
  for _, b in ipairs(cell.contents) do
    if b.content then
      local m, w = ilen(b.content)
      n = n + m
      if w > longest then longest = w end
    end
  end
  return n, longest
end

-- a cell of numbers only, such as "0.986 (0.975 to 0.994)" or "37 of 51"
local function is_numeric(cell)
  local text = pandoc.utils.stringify(pandoc.Blocks(cell.contents))
  text = text:gsub('−', '-'):gsub('–', '-'):gsub(' to ', ' '):gsub(' of ', ' ')
  return text:match('^[%d%s%.,%(%)%%%+%-/:]+$') ~= nil
end

local function cell_latex(cell, bold)
  local blocks = pandoc.Blocks(cell.contents):walk(inline_filter)
  local s = pandoc.write(pandoc.Pandoc(blocks), 'latex', { wrap_text = 'wrap-none' })
  s = s:gsub('%s+$', ''):gsub('\n', ' ')
  if bold and s ~= '' then s = '\\textbf{' .. s .. '}' end
  return s
end

local function Table(tbl)
  count = count + 1
  local caption = captions[count]
  assert(caption, 'no caption for table ' .. count)
  local ncol = #tbl.colspecs
  local head = tbl.head.rows[1]
  local rows = {}
  for _, body in ipairs(tbl.bodies) do
    for _, row in ipairs(body.body) do rows[#rows + 1] = row end
  end

  -- per column: the longest cell, the mean body cell, the longest unbreakable part
  local maxlen, meanlen, maxword = {}, {}, {}
  for j = 1, ncol do maxlen[j], meanlen[j], maxword[j] = 0, 0, 0 end
  local function measure(row, is_body)
    for j, cell in ipairs(row.cells) do
      local n, w = cell_len(cell)
      -- a short cell (a number, a name) is not broken, and neither is a value with its interval
      if n <= 14 or (n <= 26 and is_numeric(cell)) then w = n end
      if n > maxlen[j] then maxlen[j] = n end
      if w > maxword[j] then maxword[j] = w end
      if is_body then meanlen[j] = meanlen[j] + n / #rows end
    end
  end
  measure(head, false)
  for _, row in ipairs(rows) do measure(row, true) end

  local natural = 2 * ncol
  for j = 1, ncol do natural = natural + maxlen[j] end

  local size, spec, env
  local width = {} -- characters per column, to estimate the table's height
  for j = 1, ncol do width[j] = math.max(maxlen[j], 1) end
  if natural <= CAPACITY.small then
    size, env = 'small', 'longtable'
  elseif natural <= CAPACITY.footnotesize and ncol >= 5 then
    size, env = 'footnotesize', 'longtable'
  end
  if env then
    spec = '@{}' .. string.rep('l', ncol) .. '@{}'
  else
    env = 'xltabular'
    if ncol <= 4 then size = 'small'
    elseif ncol <= 6 then size = natural <= 150 and 'small' or 'footnotesize'
    elseif ncol == 7 then size = 'footnotesize'
    else size = 'scriptsize' end
    -- short columns keep their natural width, as long as they leave about half of the line to the rest
    local is_short, fixed = {}, 2 * ncol
    for j = 1, ncol do
      local limit = j == 1 and FIRST_SHORT or SHORT
      if maxlen[j] <= limit and fixed + maxlen[j] <= 0.55 * CAPACITY[size] then
        is_short[j] = true; fixed = fixed + maxlen[j]
      end
    end
    local weight, total, nx = {}, 0, 0
    for j = 1, ncol do
      if not is_short[j] then
        local w = math.min(math.max(0.5 * maxlen[j] + 0.5 * meanlen[j], 7), 70) ^ 0.75
        weight[j] = w; total = total + w; nx = nx + 1
      end
    end
    assert(nx > 0)
    -- no wrapped column narrower than its longest unbreakable part (up to 26 characters)
    local room = CAPACITY[size] - fixed
    for _ = 1, 4 do
      for j = 1, ncol do
        if weight[j] then
          local need = math.min(maxword[j], 26) + 1
          if room * weight[j] / total < need and need < room then
            local w = need * (total - weight[j]) / (room - need)
            total = total + (w - weight[j]); weight[j] = w
          end
        end
      end
    end
    local cols = {}
    for j = 1, ncol do
      if weight[j] then
        width[j] = math.max(room * weight[j] / total, 1)
        cols[j] = string.format('>{\\hsize=%.3f\\hsize\\RaggedRight\\arraybackslash}X', weight[j] / total * nx)
      else
        cols[j] = 'l'
      end
    end
    spec = '@{}' .. table.concat(cols, ' ') .. '@{}'
  end

  -- the height in text lines: of the body, of its first row, of the header
  local function row_lines(row)
    local tallest = 1
    for j, cell in ipairs(row.cells) do
      local n = cell_len(cell)
      tallest = math.max(tallest, math.ceil(n / width[j]))
    end
    return tallest
  end
  local lines, first = 0, 0
  for i, row in ipairs(rows) do
    local h = row_lines(row)
    lines = lines + h
    if i == 1 then first = h end
  end
  -- What must fit on the page where the table starts, in points: caption, rules, header, and
  -- all rows of a short table or the first row of a longer one. The page is broken before the
  -- table when that does not fit (and build.py does the same before a heading that the table
  -- follows at once). Rows are not tied with \\*: a page break before a longtable whose first
  -- rows cannot be separated puts the "continued" header in front of the table.
  -- rows with wrapped cells are set apart by a little space
  local spaced = env == 'xltabular' and lines > #rows
  local short = lines <= KEEP_LINES
  local body = short and lines or first
  local gaps = spaced and short and 2 * #rows or 0
  local need = math.ceil(1.05 * ((row_lines(head) + body) * LINE[size] + gaps + 30))

  local function row_latex(row, bold, keep)
    local cells = {}
    for j, cell in ipairs(row.cells) do cells[j] = cell_latex(cell, bold) end
    local ending = keep and ' \\\\*' or ' \\\\'
    if spaced and not bold then ending = ending .. '[2pt]' end
    return table.concat(cells, ' & ') .. ending
  end

  local out = {}
  local function add(s) out[#out + 1] = s end
  if count <= whole then
    -- a table of the main body: a float
    local inner = env == 'xltabular' and 'tabularx' or 'tabular'
    add('\\begin{table}[!htb]')
    add('\\centering\\' .. size .. '\\setlength{\\tabcolsep}{4.5pt}')
    add('\\caption{' .. caption .. '}\\label{tab:' .. count .. '}')
    if inner == 'tabularx' then
      add('\\begin{tabularx}{\\linewidth}{' .. spec .. '}')
    else
      add('\\begin{tabular}{' .. spec .. '}')
    end
    add('\\toprule')
    add(row_latex(head, true, false))
    add('\\midrule')
    for i, row in ipairs(rows) do
      local line = row_latex(row, false, false)
      -- no extra space under the last row
      if i == #rows then line = line:gsub('%[2pt%]$', '') end
      add(line)
    end
    add('\\bottomrule')
    add('\\end{' .. inner .. '}')
    add('\\end{table}')
    return pandoc.RawBlock('latex', table.concat(out, '\n'))
  end
  add('%NEED ' .. need)
  add('\\Needspace{' .. need .. 'pt}')
  add('{\\' .. size .. '\\setlength{\\tabcolsep}{4.5pt}\\setlength{\\LTcapwidth}{\\linewidth}')
  if env == 'xltabular' then
    add('\\begin{xltabular}{\\linewidth}{' .. spec .. '}')
  else
    add('\\begin{longtable}{' .. spec .. '}')
  end
  add('\\caption{' .. caption .. '}\\label{tab:' .. count .. '}\\\\*')
  add('\\toprule')
  add(row_latex(head, true, true))
  add('\\midrule')
  add('\\endfirsthead')
  add('\\multicolumn{' .. ncol .. '}{@{}l@{}}{\\emph{Table \\thetable, continued}}\\\\*')
  add('\\toprule')
  add(row_latex(head, true, true))
  add('\\midrule')
  add('\\endhead')
  add('\\bottomrule')
  add('\\endlastfoot')
  for i, row in ipairs(rows) do
    -- the last row does not go to the next page alone
    local line = row_latex(row, false, i == #rows - 1)
    if i == #rows then line = line:gsub('%[2pt%]$', '') end
    add(line)
  end
  add('\\end{' .. env .. '}')
  add('}')
  return pandoc.RawBlock('latex', table.concat(out, '\n'))
end

-- tables first (they measure the cells before code spans turn into raw LaTeX), then the rest
return { { Table = Table }, inline_filter }
