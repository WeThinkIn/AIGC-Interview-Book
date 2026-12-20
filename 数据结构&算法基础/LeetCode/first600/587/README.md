# 587. 安装栅栏

困难 · 算法 · [原题](https://leetcode.cn/problems/erect-the-fence/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../586/README.md) · [下一题](../588/README.md)

用最短围栏围住平面中的所有树，找出所有恰好位于边界上的树。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/erect-the-fence/submissions/764148629/) | 88/88 | 27 ms | 92.11% | 19.5 MB | 94.74% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用单调链保留凸包边上的共线点

按横纵坐标排序，正向和反向各构造一条凸包链。当末尾两点和新点产生严格右转时，删除中间点，保留共线情形。

### 为什么成立

严格右转说明中间点偏向当前凸包链的内部，不能成为这一侧支撑边的边界点。正反两条链合起来覆盖整个边界，每个点在每条链中至多进出一次。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

所有点共线时上下两条链包含相同的点，末尾还需要去重。叉积使用整数可避免浮点误差。

### Python 3

```python
class Solution:
    def outerTrees(self, trees):
        def cross(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

        def chain(points):
            stack = []
            for p in points:
                while len(stack) > 1 and cross(stack[-2], stack[-1], p) < 0:
                    stack.pop()
                stack.append(p)
            return stack

        pts = sorted(trees)
        if len(pts) < 4:
            return pts
        res = chain(pts)[:-1] + chain(reversed(pts))[:-1]
        return [list(p) for p in dict.fromkeys(map(tuple, res))]
```

## C++ 与 Java 的实现细节

分别沿两个方向构造凸包的上下链。只在严格右转时弹出前一点，保留同一条边上的共线点。全部点共线时两条链会重叠，按排序后的编号去重。时间 O(n log n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> outerTrees(vector<vector<int>>& trees) {
        sort(trees.begin(), trees.end());
        auto cross = [](const auto& a, const auto& b, const auto& c) {
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        };
        int n = trees.size();
        vector<char> seen(n);
        for (int pass = 0; pass < 2; pass++) {
            vector<int> st;
            for (int i = 0; i < n; i++) {
                int p = pass ? n - 1 - i : i;
                while (st.size() >= 2 &&
                       cross(trees[st[st.size() - 2]], trees[st.back()], trees[p]) < 0)
                    st.pop_back();
                st.push_back(p);
            }
            for (int x : st)
                seen[x] = 1;
        }
        vector<vector<int>> out;
        for (int i = 0; i < n; i++)
            if (seen[i]) out.push_back(trees[i]);
        return out;
    }
};
```

### Java

```java
class Solution {
    private int cross(int[] a, int[] b, int[] c) {
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    }
    public int[][] outerTrees(int[][] trees) {
        Arrays.sort(trees,
            (a, b) -> a[0] == b[0] ? Integer.compare(a[1], b[1]) : Integer.compare(a[0], b[0]));
        int n = trees.length;
        boolean[] seen = new boolean[n];
        int[] st = new int[n];
        for (int pass = 0; pass < 2; pass++) {
            int size = 0;
            for (int i = 0; i < n; i++) {
                int p = pass == 0 ? i : n - 1 - i;
                while (size >= 2 && cross(trees[st[size - 2]], trees[st[size - 1]], trees[p]) < 0)
                    size--;
                st[size++] = p;
            }
            for (int i = 0; i < size; i++)
                seen[st[i]] = true;
        }
        List<int[]> ans = new ArrayList<>();
        for (int i = 0; i < n; i++)
            if (seen[i]) ans.add(trees[i]);
        return ans.toArray(new int[ans.size()][]);
    }
}
```

## 本地复核

Python 3 通过 2 + 46 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
