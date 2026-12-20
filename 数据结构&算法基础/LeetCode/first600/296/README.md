# 296. 最佳的碰头地点

困难 · 算法 · [原题](https://leetcode.cn/problems/best-meeting-point/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../295/README.md) · [下一题](../297/README.md)

在网格上选择一个点，使所有住户到它的曼哈顿距离总和最小。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0296.Best%20Meeting%20Point/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 分别沿行与列收集有序坐标

按行收集每位住户的行坐标，按列收集列坐标，两个列表都已排序。分别把最左与最右的坐标配对，累加配对距离。

### 为什么成立

一维距离和在中位数处最小。每一对最外端坐标的中间区间都包含中位数，在这个区间内两者距离之和就是端点差。横纵坐标可以独立优化。

时间复杂度为 `O(mn)`，辅助空间为 `O(m+h)，h 为住户数`。

### 边界条件

奇数个坐标留下的中间项贡献为零，偶数个坐标在两个中位值之间均可取最优。

### Python 3

```python
class Solution:
    def minTotalDistance(self, grid):
        rows = []
        cols = []
        for i, row in enumerate(grid):
            rows.extend([i] * sum(row))
        for j, col in enumerate(zip(*grid)):
            cols.extend([j] * sum(col))

        def cost(a):
            return sum(a[-i - 1] - a[i] for i in range(len(a) // 2))

        return cost(rows) + cost(cols)
```

## C++ 与 Java 的实现细节

把曼哈顿距离拆成行与列的独立贡献。每条分界线至少要让人数较少一侧跨过，选择中位数行和列时这些下界可以同时达到。只保存行列频次，时间 O(mn)，空间 O(m+n)。

### C++

```cpp
class Solution {
public:
    int minTotalDistance(vector<vector<int>>& grid) {
        int m = grid.size(), n = grid[0].size(), count = 0;
        vector<int> rows(m), cols(n);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (grid[i][j] == 1) {
                    rows[i]++;
                    cols[j]++;
                    count++;
                }
        int ans = 0, s = 0;
        for (int x : rows) {
            s += x;
            ans += min(s, count - s);
        }
        s = 0;
        for (int x : cols) {
            s += x;
            ans += min(s, count - s);
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int minTotalDistance(int[][] grid) {
        int m = grid.length, n = grid[0].length, count = 0;
        int[] rows = new int[m], cols = new int[n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (grid[i][j] == 1) {
                    rows[i]++;
                    cols[j]++;
                    count++;
                }
        int ans = 0, s = 0;
        for (int x : rows) {
            s += x;
            ans += Math.min(s, count - s);
        }
        s = 0;
        for (int x : cols) {
            s += x;
            ans += Math.min(s, count - s);
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 120 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
