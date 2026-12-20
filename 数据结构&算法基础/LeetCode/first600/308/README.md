# 308. 二维区域和检索 - 矩阵可修改

中等 · 算法 · [原题](https://leetcode.cn/problems/range-sum-query-2d-mutable/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../307/README.md) · [下一题](../309/README.md)

维护可以单点赋值的矩阵，支持任意闭合子矩形求和。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0308.Range%20Sum%20Query%202D%20-%20Mutable/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 线性建二维树状数组，查询用四个前缀

建表时先沿列再沿行把每个部分和传给父区间。修改使用新旧值之差更新覆盖该点的全部块，查询通过四个二维前缀相减得到。

### 为什么成立

一维树状数组沿最低置位分解不相交前缀。两个方向取笛卡尔积后就覆盖整个前缀矩形且无重叠，容斥后只剩所求矩形。

时间复杂度为 `构建 O(mn)，单次修改或查询 O(log(m+1) log(n+1))`，辅助空间为 `O(mn)`。

### 边界条件

内部按一开始计数，前缀参数为行列数量。零行或零列的前缀和返回零。

### Python 3

```python
class NumMatrix:
    def __init__(self, matrix):
        self.a = [r[:] for r in matrix]
        self.m, self.n = len(matrix), len(matrix[0])
        self.b = [[0] * (self.n + 1)] + [[0] + r for r in matrix]
        for row in self.b[1:]:
            for j in range(1, self.n + 1):
                p = j + (j & -j)
                if p <= self.n:
                    row[p] += row[j]
        for i in range(1, self.m + 1):
            p = i + (i & -i)
            if p <= self.m:
                for j in range(1, self.n + 1):
                    self.b[p][j] += self.b[i][j]

    def update(self, row, col, val):
        v = val - self.a[row][col]
        self.a[row][col] = val
        i = row + 1
        while i <= self.m:
            j = col + 1
            while j <= self.n:
                self.b[i][j] += v
                j += j & -j
            i += i & -i

    def _prefix(self, i, j):
        s = 0
        while i:
            y = j
            while y:
                s += self.b[i][y]
                y -= y & -y
            i -= i & -i
        return s

    def sumRegion(self, row1, col1, row2, col2):
        f = self._prefix
        return (
            f(row2 + 1, col2 + 1)
            - f(row1, col2 + 1)
            - f(row2 + 1, col1)
            + f(row1, col1)
        )
```

## C++ 与 Java 的实现细节

二维树状数组在两个坐标上分别按最低置位跳转。单点修改只传播新旧值的差，查询用四个前缀矩形容斥。构造 O(mn log(m+1) log(n+1))，单次操作 O(log(m+1) log(n+1))，空间 O(mn)。

### C++

```cpp
class NumMatrix {
    vector<vector<int>> a, bit;
    int prefix(int r, int c) {
        int ans = 0;
        for (int i = r; i > 0; i -= i & -i)
            for (int j = c; j > 0; j -= j & -j)
                ans += bit[i][j];
        return ans;
    }

public:
    NumMatrix(vector<vector<int>>& matrix)
        : a(matrix.size(), vector<int>(matrix[0].size())),
          bit(matrix.size() + 1, vector<int>(matrix[0].size() + 1)) {
        for (int i = 0; i < a.size(); i++)
            for (int j = 0; j < a[0].size(); j++)
                update(i, j, matrix[i][j]);
    }
    void update(int r, int c, int val) {
        int delta = val - a[r][c];
        a[r][c] = val;
        for (int i = r + 1; i < bit.size(); i += i & -i)
            for (int j = c + 1; j < bit[i].size(); j += j & -j)
                bit[i][j] += delta;
    }
    int sumRegion(int i, int j, int r, int c) {
        return prefix(r + 1, c + 1) - prefix(r + 1, j) - prefix(i, c + 1) + prefix(i, j);
    }
};
```

### Java

```java
class NumMatrix {
    private final int[][] a, bit;
    private int prefix(int r, int c) {
        int ans = 0;
        for (int i = r; i > 0; i -= i & -i)
            for (int j = c; j > 0; j -= j & -j)
                ans += bit[i][j];
        return ans;
    }
    public NumMatrix(int[][] matrix) {
        int m = matrix.length, n = matrix[0].length;
        a = new int[m][n];
        bit = new int[m + 1][n + 1];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                update(i, j, matrix[i][j]);
    }
    public void update(int r, int c, int val) {
        int delta = val - a[r][c];
        a[r][c] = val;
        for (int i = r + 1; i < bit.length; i += i & -i)
            for (int j = c + 1; j < bit[i].length; j += j & -j)
                bit[i][j] += delta;
    }
    public int sumRegion(int i, int j, int r, int c) {
        return prefix(r + 1, c + 1) - prefix(r + 1, j) - prefix(i, c + 1) + prefix(i, j);
    }
}
```

## 本地复核

Python 3 通过 2400 项断言、C++ 通过 0 + 2 组、Java 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
