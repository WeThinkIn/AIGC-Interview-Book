class Solution {
public:
    int depthSumInverse(vector<NestedInteger>& nestedList) {
        int weighted = 0, total = 0, deepest = 0;
        auto dfs = [&](auto&& self, const vector<NestedInteger>& a, int d) -> void {
            for (auto& t : a)
                if (t.isInteger()) {
                    int x = t.getInteger();
                    weighted += x * d;
                    total += x;
                    deepest = max(deepest, d);
                } else
                    self(self, t.getList(), d + 1);
        };
        dfs(dfs, nestedList, 1);
        return (deepest + 1) * total - weighted;
    }
};
