class CharacterGrid:
    def __init__(self, width, height, font):
        self.font = font
        self.cell_width, self.cell_height = font.size("M")
        self.columns = max(1, width // self.cell_width)
        self.rows = max(1, height // self.cell_height)
        self.cells = [[None for _ in range(self.columns)] for _ in range(self.rows)]

    def put(self, x, y, char, color):
        if 0 <= x < self.columns and 0 <= y < self.rows and char != " ":
            self.cells[y][x] = (char, color)

    def text(self, x, y, value, color):
        for offset, char in enumerate(value):
            self.put(x + offset, y, char, color)

    def centered_text(self, y, value, color):
        self.text((self.columns - len(value)) // 2, y, value, color)

    def lines(self, x, y, lines, color):
        for row, line in enumerate(lines):
            self.text(x, y + row, line, color)

    def blits(self, screen):
        glyphs = {}
        blits = []
        for row, cells in enumerate(self.cells):
            for column, cell in enumerate(cells):
                if cell is None:
                    continue
                char, color = cell
                key = (char, color)
                glyph = glyphs.get(key)
                if glyph is None:
                    glyph = self.font.render(char, True, color)
                    glyphs[key] = glyph
                blits.append((glyph, (column * self.cell_width, row * self.cell_height)))
        screen.blits(blits, doreturn=False)
