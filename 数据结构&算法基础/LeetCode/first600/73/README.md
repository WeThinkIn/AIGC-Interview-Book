# 73. 矩阵置零

中等 · 算法 · [原题](https://leetcode.cn/problems/set-matrix-zeroes/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../72/README.md) · [下一题](../74/README.md)

把原矩阵中含有零的每行、每列都原地置零。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/set-matrix-zeroes/submissions/764027627/) | 215/215 | 6 ms | 62.03% | 20.5 MB | 45.77% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/set-matrix-zeroes/submissions/764170284/) | 215/215 | 0 ms | 100.00% | 20.4 MB | 99.06% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/set-matrix-zeroes/submissions/764170342/) | 215/215 | 1 ms | 99.87% | 47 MB | 20.92% |

</div>

## 借用首行和首列记录清零标记

先分别记下首行和首列最初是否有零。再扫描内部区域，把发现的零投影到对应行首和列首。根据标记处理内部，最后处理首行和首列。

### 为什么成立

标记阶段只写边界，未处理的内部格仍保留原值。清零阶段只读标记，不会把新产生的零继续扩散。首行首列的独立标记消除了左上角的二义性。

时间复杂度为 `O(mn)`，辅助空间为 `O(1)`。

### 边界条件

单行矩阵或单列矩阵也要保留最初的标记。如果边扫描边把整行清零，可能误清整张矩阵。

### Python 3

```python
class Solution:
    def setZeroes(self, matrix: list[list[int]]) -> None:
        first_row = 0 in matrix[0]
        first_col = any(row[0] == 0 for row in matrix)
        rows, cols = len(matrix), len(matrix[0])
        for i in range(1, rows):
            for j in range(1, cols):
                if matrix[i][j] == 0:
                    matrix[i][0] = matrix[0][j] = 0
        for i in range(1, rows):
            for j in range(1, cols):
                if matrix[i][0] == 0 or matrix[0][j] == 0:
                    matrix[i][j] = 0
        if first_row:
            for j in range(cols):
                matrix[0][j] = 0
        if first_col:
            for row in matrix:
                row[0] = 0
```

## C++ 与 Java 的实现细节

复用首行和首列存储行列标记，另用一个布尔变量记录首列原来是否有零。自下而上清零，最后处理首行，避免提前破坏标记。时间 O(mn)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    void setZeroes(vector<vector<int>>& matrix) {
        int m = matrix.size(), n = matrix[0].size();
        bool zero = false;
        for (int i = 0; i < m; i++) {
            if (matrix[i][0] == 0) zero = true;
            for (int j = 1; j < n; j++)
                if (matrix[i][j] == 0) matrix[i][0] = matrix[0][j] = 0;
        }
        for (int i = m - 1; i >= 0; i--) {
            for (int j = 1; j < n; j++)
                if (matrix[i][0] == 0 || matrix[0][j] == 0) matrix[i][j] = 0;
            if (zero) matrix[i][0] = 0;
        }
    }
};
```

### Java

```java
class Solution {
    public void setZeroes(int[][] matrix) {
        int m = matrix.length, n = matrix[0].length;
        boolean zero = false;
        for (int i = 0; i < m; i++) {
            if (matrix[i][0] == 0)
                zero = true;
            for (int j = 1; j < n; j++)
                if (matrix[i][j] == 0)
                    matrix[i][0] = matrix[0][j] = 0;
        }
        for (int i = m - 1; i >= 0; i--) {
            for (int j = 1; j < n; j++)
                if (matrix[i][0] == 0 || matrix[0][j] == 0)
                    matrix[i][j] = 0;
            if (zero)
                matrix[i][0] = 0;
        }
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
