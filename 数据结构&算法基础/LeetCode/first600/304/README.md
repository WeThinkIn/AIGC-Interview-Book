# 304. 二维区域和检索 - 矩阵不可变

中等 · 算法 · [原题](https://leetcode.cn/problems/range-sum-query-2d-immutable/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../303/README.md) · [下一题](../305/README.md)

给定不再改动的矩阵，多次计算指定闭矩形内的数值总和。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/range-sum-query-2d-immutable/submissions/764040497/) | 22/22 | 81 ms | 98.12% | 33.2 MB | 36.93% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 二维前缀和配合四角容斥

额外保留一行一列零。构建时把当前行的前缀和加到上一行的同列前缀。查询时取右下角的大矩形，减去上方和左方两条带。

### 为什么成立

上方与左方的交叠部分被减去了两次，需要加回一次。四个前缀的组合恰好让指定矩形内的每个位置保留一次。

时间复杂度为 `预处理 O(mn)，每次查询 O(1)`，辅助空间为 `O(mn)`。

### 边界条件

右下角的行号、列号都要加一。单格和从首行首列开始的查询可以使用相同公式。

### Python 3

```python
class NumMatrix:
    def __init__(self, matrix):
        cols = len(matrix[0]) if matrix else 0
        self.sums = [[0] * (cols + 1)]
        for row in matrix:
            line = [0]
            running = 0
            prev = self.sums[-1]
            for j, x in enumerate(row, 1):
                running += x
                line.append(running + prev[j])
            self.sums.append(line)

    def sumRegion(self, row1, col1, row2, col2):
        a = self.sums[row1]
        b = self.sums[row2 + 1]
        return b[col2 + 1] - b[col1] - a[col2 + 1] + a[col1]
```

## C++ 与 Java 的实现细节

逐行维护本行累计值并加上方矩形和。查询时对四个前缀矩形做容斥，额外零行与零列消除边界分支。构造时间和空间 O(mn)，查询 O(1)。

### C++

```cpp
class NumMatrix {
    vector<vector<long long>> s;

public:
    NumMatrix(vector<vector<int>>& a) : s(a.size() + 1, vector<long long>(a[0].size() + 1)) {
        for (int i = 0; i < a.size(); i++) {
            long long row = 0;
            for (int j = 0; j < a[0].size(); j++) {
                row += a[i][j];
                s[i + 1][j + 1] = s[i][j + 1] + row;
            }
        }
    }
    int sumRegion(int i, int j, int r, int c) {
        return s[r + 1][c + 1] - s[i][c + 1] - s[r + 1][j] + s[i][j];
    }
};
```

### Java

```java
class NumMatrix {
    private final long[][] s;
    public NumMatrix(int[][] a) {
        s = new long[a.length + 1][a[0].length + 1];
        for (int i = 0; i < a.length; i++) {
            long row = 0;
            for (int j = 0; j < a[0].length; j++) {
                row += a[i][j];
                s[i + 1][j + 1] = s[i][j + 1] + row;
            }
        }
    }
    public int sumRegion(int i, int j, int r, int c) {
        return (int) (s[r + 1][c + 1] - s[i][c + 1] - s[r + 1][j] + s[i][j]);
    }
}
```

## 本地复核

Python 3 通过 1 + 100 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
