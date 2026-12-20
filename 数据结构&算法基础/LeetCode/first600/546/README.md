# 546. 移除盒子

困难 · 算法 · [原题](https://leetcode.cn/problems/remove-boxes/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../545/README.md) · [下一题](../547/README.md)

连续移除同色盒子获得数量平方的分数，求最高总分。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/remove-boxes/submissions/764054463/) | 63/63 | 398 ms | 94.00% | 36.4 MB | 56.00% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 压缩同色段并记忆右侧附加数量

先合并相邻同色盒子，串起同种颜色的前驱段。区间状态还保留将来能和右端一起移除的额外个数。枚举直接移除右端，或先清空它和某个同色段之间的区间。

### 为什么成立

同色相邻盒子不必拆开，合并消除的平方和收益至少和分开一样。右端若要并入更早的同色段，两者之间必须先全清空。枚举它首先并到哪一段就覆盖了所有有用的保留方案。

时间复杂度为 `O(n⁴) 最坏`，辅助空间为 `O(n³) 最坏`。

### 边界条件

只有保留右端时才把额外数量转交同色段；中间独立清空的区间没有附加盒子。

### Python 3

```python
from functools import cache
from itertools import groupby


class Solution:
    def removeBoxes(self, boxes):
        sizes, prior, last = [], [], {}
        for color, run in groupby(boxes):
            prior.append(last.get(color, -1))
            last[color] = len(sizes)
            sizes.append(sum(1 for _ in run))

        @cache
        def best(i, j, extra):
            if i > j:
                return 0
            count = sizes[j] + extra
            ans = best(i, j - 1, 0) + count * count
            p = prior[j]
            while p >= i:
                ans = max(ans, best(p + 1, j - 1, 0) + best(i, p, count))
                p = prior[p]
            return ans

        return best(0, len(sizes) - 1, 0)
```

## C++ 与 Java 的实现细节

区间状态额外记录右端外面已经积累的同色盒子数。先把连续同色尾段并入该计数，再比较立刻删除与先清空中段、合并到左侧同色段这两类选择。状态按一维下标存储，时间上界 O(n⁴)，空间 O(n³)。

### C++

```cpp
class Solution {
    int solve(const vector<int>& a, int l, int r, int k, int n, vector<int>& memo) {
        if (l > r) return 0;
        while (l < r && a[r] == a[r - 1]) {
            r--;
            k++;
        }
        int id = (l * n + r) * n + k;
        if (memo[id] != 0) return memo[id];
        int best = solve(a, l, r - 1, 0, n, memo) + (k + 1) * (k + 1);
        for (int i = l; i < r; i++)
            if (a[i] == a[r] && a[i + 1] != a[i])
                best =
                    max(best, solve(a, l, i, k + 1, n, memo) + solve(a, i + 1, r - 1, 0, n, memo));
        return memo[id] = best;
    }

public:
    int removeBoxes(vector<int>& boxes) {
        int n = boxes.size();
        vector<int> memo(n * n * n);
        return solve(boxes, 0, n - 1, 0, n, memo);
    }
};
```

### Java

```java
class Solution {
    private int solve(int[] a, int l, int r, int k, int n, int[] memo) {
        if (l > r) return 0;
        while (l < r && a[r] == a[r - 1]) {
            r--;
            k++;
        }
        int id = (l * n + r) * n + k;
        if (memo[id] != 0) return memo[id];
        int best = solve(a, l, r - 1, 0, n, memo) + (k + 1) * (k + 1);
        for (int i = l; i < r; i++)
            if (a[i] == a[r] && a[i + 1] != a[i])
                best = Math.max(
                    best, solve(a, l, i, k + 1, n, memo) + solve(a, i + 1, r - 1, 0, n, memo));
        return memo[id] = best;
    }
    public int removeBoxes(int[] boxes) {
        int n = boxes.length;
        return solve(boxes, 0, n - 1, 0, n, new int[n * n * n]);
    }
}
```

## 本地复核

Python 3 通过 3 + 22 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
