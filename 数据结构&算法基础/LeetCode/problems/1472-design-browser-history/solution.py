class BrowserHistory:
    def __init__(self, homepage):
        self.pages = [homepage]
        self.pos = self.end = 0

    def visit(self, url):
        self.pos += 1
        if self.pos == len(self.pages):
            self.pages.append(url)
        else:
            self.pages[self.pos] = url
        self.end = self.pos

    def back(self, steps):
        self.pos = max(0, self.pos - steps)
        return self.pages[self.pos]

    def forward(self, steps):
        self.pos = min(self.end, self.pos + steps)
        return self.pages[self.pos]
