# 85. 最大矩形

困难 · 算法 · [原题](https://leetcode.cn/problems/maximal-rectangle/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../84/README.md) · [下一题](../86/README.md)

求二进制矩阵中只包含字符 1 的最大矩形面积。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/maximal-rectangle/submissions/764035689/) | 76/76 | 28 ms | 98.15% | 24.1 MB | 95.37% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 逐行把全一矩形转成柱状图

为每列维护截至当前行向上的连续 1 高度。每读一行，用单调栈在这一排高度中找最大矩形。末尾添一根零高柱，使仍未结算的正高度出栈。

### 为什么成立

每个全一矩形都以某一行为底边。固定底边后，一段列区间允许的最大高度等于区间最矮柱。遇到更矮的右边界时出栈即可结算对应宽度；等高柱中最左的一根最终会得到完整宽度。

时间复杂度为 `O(mn)`，辅助空间为 `O(n)`。

### 边界条件

栈底 −1 同时表示左侧虚拟边界，所索引的末尾高度始终为零。格子存放的是字符，不能与整数 1 比较。

### Python 3

```python
class Solution:
    def maximalRectangle(self, matrix: list[list[str]]) -> int:
        cols = len(matrix[0])
        heights = [0] * (cols + 1)
        best = 0
        for row in matrix:
            stack = [-1]
            for j in range(cols + 1):
                if j < cols:
                    heights[j] = heights[j] + 1 if row[j] == "1" else 0
                while heights[stack[-1]] > heights[j]:
                    h = heights[stack.pop()]
                    area = h * (j - stack[-1] - 1)
                    if area > best:
                        best = area
                stack.append(j)
        return best
```

## C++ 与 Java 的实现细节

以每行为底维护连续一的高度，再用单调栈计算该行柱状图的最大矩形。末尾补零使剩余高柱全部出栈。时间 O(mn)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int maximalRectangle(vector<vector<char>>& matrix) {
        int m = matrix.size(), n = matrix[0].size(), best = 0;
        vector<int> h(n + 1), st(n + 1);
        for (int i = 0; i < m; i++) {
            int top = 0;
            for (int j = 0; j <= n; j++) {
                if (j < n) h[j] = matrix[i][j] == '1' ? h[j] + 1 : 0;
                while (top > 0 && h[st[top - 1]] >= h[j]) {
                    int x = st[--top];
                    int left = top == 0 ? -1 : st[top - 1];
                    best = max(best, h[x] * (j - left - 1));
                }
                st[top++] = j;
            }
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int maximalRectangle(char[][] matrix) {
        int m = matrix.length, n = matrix[0].length, best = 0;
        int[] h = new int[n + 1], st = new int[n + 1];
        for (int i = 0; i < m; i++) {
            int top = 0;
            for (int j = 0; j <= n; j++) {
                if (j < n)
                    h[j] = matrix[i][j] == '1' ? h[j] + 1 : 0;
                while (top > 0 && h[st[top - 1]] >= h[j]) {
                    int x = st[--top];
                    int left = top == 0 ? -1 : st[top - 1];
                    best = Math.max(best, h[x] * (j - left - 1));
                }
                st[top++] = j;
            }
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
