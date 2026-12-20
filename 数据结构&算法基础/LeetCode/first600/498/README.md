# 498. 对角线遍历

中等 · 算法 · [原题](https://leetcode.cn/problems/diagonal-traverse/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../497/README.md) · [下一题](../499/README.md)

按斜向交替行进的顺序输出矩阵所有元素。

Python 3 推荐先看[基础解](main.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/diagonal-traverse/submissions/764052514/) | 33/33 | 11 ms | 64.36% | 21.1 MB | 86.19% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/diagonal-traverse/submissions/764160722/) | 33/33 | 20 ms | 17.45% | 22.2 MB | 5.27% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按行列下标和交替遍历

同一条反对角线上的行列下标和固定。逐一枚举这个和，由矩阵边界求合法行号区间，按奇偶决定行号递增或递减。

### 为什么成立

每个位置都唯一对应一个下标和与行号。给定和后列号随之确定，在合法范围内完整遍历就能不重不漏地覆盖整条对角线。

时间复杂度为 `O(mn)`，辅助空间为 `O(1)，不计输出`。

### 边界条件

矩阵可以不是方阵，行号下界要结合列数计算。第一条线从偶数和零开始。

### Python 3 · 基础解

```python
class Solution:
    def findDiagonalOrder(self, mat):
        m, n = len(mat), len(mat[0])
        out = []
        for s in range(m + n - 1):
            lo = max(0, s - n + 1)
            hi = min(s, m - 1)
            for i in range(lo, hi + 1) if s % 2 else range(hi, lo - 1, -1):
                out.append(mat[i][s - i])
        return out
```

## 按行列下标和分桶，再交替读取

按行扫描，将元素追加到对应的反对角线列表。各条线第一次出现时的编号递增，按字典插入顺序读取，并逆序输出偶数编号的线。

同一反对角线上的格子恰有相同的行列下标和。每条线在按行扫描时总是从上到下进入列表，按方向决定是否反转即可。

时间为 O(mn)，辅助空间为 O(mn)，不计结果。单行或单列时每条线只有一个元素。该写法额外保存全部对角线。

### Python 3 · 对照解

```python
from collections import defaultdict


class Solution:
    def findDiagonalOrder(self, mat):
        lines = defaultdict(list)
        for i, row in enumerate(mat):
            for j, x in enumerate(row):
                lines[i + j].append(x)
        ans = []
        for i, v in lines.items():
            ans.extend(v if i % 2 else reversed(v))
        return ans
```

## C++ 与 Java 的实现细节

同一对角线上行列下标之和固定。用行列边界限制行号范围，偶数对角线从下往上读，奇数对角线从上往下读。时间 O(mn)，除结果外空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> findDiagonalOrder(vector<vector<int>>& mat) {
        int m = mat.size(), n = mat[0].size(), pos = 0;
        vector<int> out(m * n);
        for (int d = 0; d < m + n - 1; d++) {
            int a = max(0, d - n + 1), b = min(d, m - 1);
            if (d % 2 == 0) {
                for (int i = b; i >= a; i--)
                    out[pos++] = mat[i][d - i];
            } else {
                for (int i = a; i <= b; i++)
                    out[pos++] = mat[i][d - i];
            }
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public int[] findDiagonalOrder(int[][] mat) {
        int m = mat.length, n = mat[0].length, pos = 0;
        int[] out = new int[m * n];
        for (int d = 0; d < m + n - 1; d++) {
            int a = Math.max(0, d - n + 1), b = Math.min(d, m - 1);
            if (d % 2 == 0) {
                for (int i = b; i >= a; i--)
                    out[pos++] = mat[i][d - i];
            } else {
                for (int i = a; i <= b; i++)
                    out[pos++] = mat[i][d - i];
            }
        }
        return out;
    }
}
```

## 本地复核

基础解 通过 2 + 65 组、对照解 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
