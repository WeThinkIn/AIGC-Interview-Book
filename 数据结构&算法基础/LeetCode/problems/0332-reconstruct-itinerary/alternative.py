class Solution:
    def findItinerary(self, tickets):
        g = {}
        for a, b in tickets:
            g.setdefault(a, []).append(b)
        for dest in g.values():
            dest.sort(reverse=True)
        path = []

        def visit(u):
            dest = g.get(u)
            while dest:
                visit(dest.pop())
            path.append(u)

        visit("JFK")
        path.reverse()
        return path
