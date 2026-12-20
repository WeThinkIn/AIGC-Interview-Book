# 73. 矩阵置零

Hot 100 · 第 18 题 · 矩阵

中等 · 算法 · [原题](https://leetcode.cn/problems/set-matrix-zeroes/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../41/README.md) · [下一题](../54/README.md)

把含零元素的行与列全部置零。

**数据范围与要求**　矩阵行数、列数各在 1 到 200 之间，元素是有符号 32 位整数。须原地置零，只有输入时已为零的位置能触发整行整列清零。

Python 3 本次推荐[对照解](variant.py)。与内存击败率最高的版本相比，时间击败率高 31.27 个百分点，内存击败率低 17.38 个百分点。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。与内存击败率最高的版本相比，时间击败率高 0.0013 个百分点，内存击败率低 59.07 个百分点。官网显示的耗时均为 1 ms，此处按击败率区分。若优先内存，可看[对照解](Alternative.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/set-matrix-zeroes/submissions/764027627/) | 215/215 | 6 ms | 62.03% | 20.5 MB | 45.77% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/set-matrix-zeroes/submissions/764187237/) | 215/215 | 1 ms | 93.31% | 20.7 MB | 28.39% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/set-matrix-zeroes/submissions/764170284/) | 215/215 | 0 ms | 100.00% | 20.4 MB | 99.06% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/set-matrix-zeroes/submissions/764232882/) | 215/215 | 1 ms | 30.68% | 20.5 MB | 80.13% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/set-matrix-zeroes/submissions/764170342/) | 215/215 | 1 ms | 99.87% | 47 MB | 20.92% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/set-matrix-zeroes/submissions/764232949/) | 215/215 | 1 ms | 99.86% | 46.7 MB | 79.99% |

</div>

## 借用首行和首列记录清零标记

先分别记下首行和首列最初是否有零。再扫描内部区域，把发现的零投影到对应行首和列首。根据标记处理内部，最后处理首行和首列。

### 手推一例

输入为 `matrix = [[1,0,3],[4,5,6],[7,8,9]]`。

原地修改后的 matrix `[[0,0,0],[4,0,6],[7,0,9]]`。

原始的零只在首行第二列，因此首行整行清空，其他两行各清空第二列。若边扫描边清零，刚写入的零会误伤本应保留的元素。

### 为什么成立

标记阶段只写边界，未处理的内部格仍保留原值。清零阶段只读标记，不会把新产生的零继续扩散。首行首列的独立标记消除了左上角的二义性。

时间复杂度为 `O(mn)`，辅助空间为 `O(1)`。

### 边界条件

单行矩阵或单列矩阵也要保留最初的标记。如果边扫描边把整行清零，可能误清整张矩阵。

### 如何选解法

允许用额外标记时，独立的行表和列表更容易核对，也便于整行写零。若追问常数额外空间，借用第一行和第一列保存标记，并单独记录这两条边本身是否要清零。两种方案都直接修改传入的矩阵。

### Python 3 · 基础解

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

## Python 3 · 先收集零的位置，再整行覆盖

先记录所有原始零所在的行列，随后整行或按列置零。所有标记都在修改前确定，不会把后来写入的零重复传播。没有零的行通过成员检查跳过逐列枚举。时间 O(mn)，辅助空间 O(m+n)，相比首行首列标记法多用空间来简化访问。

### Python 3 · 对照解

```python
class Solution:
    def setZeroes(self, matrix: list[list[int]]) -> None:
        rows = set()
        columns = set()
        for i, line in enumerate(matrix):
            if 0 in line:
                rows.add(i)
                columns.update(j for j, v in enumerate(line) if v == 0)
        if not rows:
            return
        zeros = [0] * len(matrix[0])
        for i, line in enumerate(matrix):
            if i in rows:
                line[:] = zeros
            else:
                for j in columns:
                    line[j] = 0
```

## C++ 与 Java 的实现细节

复用首行和首列存储行列标记，另用一个布尔变量记录首列原来是否有零。自下而上清零，最后处理首行，避免提前破坏标记。时间 O(mn)，空间 O(1)。

### C++ · 基础解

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

## C++ · 用独立的行标记和列标记换取连续写入

在改动矩阵之前先记下所有原始零所在的行和列。需要清空的行可整行填零，其余行只检查列标记。这样新写入的零不会影响后续判断。时间 O(mn)，辅助空间 O(m+n)。

### C++ · 对照解

```cpp
class Solution {
public:
    void setZeroes(vector<vector<int>>& matrix) {
        int m = matrix.size(), n = matrix[0].size();
        vector<char> row(m), col(n);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (matrix[i][j] == 0) row[i] = col[j] = 1;
            }
        for (int i = 0; i < m; i++) {
            if (row[i])
                fill(matrix[i].begin(), matrix[i].end(), 0);
            else
                for (int j = 0; j < n; j++)
                    if (col[j]) matrix[i][j] = 0;
        }
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 用独立的行标记和列标记换取连续写入

在改动矩阵之前先记下所有原始零所在的行和列。需要清空的行可整行填零，其余行只检查列标记。这样新写入的零不会影响后续判断。时间 O(mn)，辅助空间 O(m+n)。

### Java · 对照解

```java
class Solution {
    public void setZeroes(int[][] matrix) {
        int m = matrix.length, n = matrix[0].length;
        boolean[] row = new boolean[m], col = new boolean[n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (matrix[i][j] == 0) row[i] = col[j] = true;
            }
        for (int i = 0; i < m; i++) {
            if (row[i])
                Arrays.fill(matrix[i], 0);
            else
                for (int j = 0; j < n; j++)
                    if (col[j]) matrix[i][j] = 0;
        }
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 682 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 73` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
