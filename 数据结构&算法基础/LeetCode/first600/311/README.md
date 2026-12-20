# 311. 稀疏矩阵的乘法

中等 · 算法 · [原题](https://leetcode.cn/problems/sparse-matrix-multiplication/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../310/README.md) · [下一题](../312/README.md)

计算两个稀疏矩阵的乘积。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0311.Sparse%20Matrix%20Multiplication/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 从左矩阵非零项只访问右矩阵对应行的非零列

把右矩阵的每一行压成列号和值的列表。左矩阵每读到一个非零元素，就向右矩阵相应行中所有非零位置累加乘积。

### 为什么成立

矩阵乘法的每个贡献都由一个共同的中间下标确定。任意因子为零的项不改变和，其余乘积都会按正确行列累加一次。

时间复杂度为 `O(mk+kn+mn+P)，P 为非零乘积数`，辅助空间为 `O(k+z)，z 为右矩阵非零项数，不计输出`。

### 边界条件

整行全零时不发生乘法，输出仍按完整矩阵尺寸分配。

### Python 3

```python
class Solution:
    def multiply(self, mat1, mat2):
        m, n = len(mat1), len(mat2[0])
        right = [[(j, x) for j, x in enumerate(row) if x] for row in mat2]
        out = [[0] * n for _ in range(m)]
        for i, row in enumerate(mat1):
            for t, x in enumerate(row):
                if x:
                    for j, y in right[t]:
                        out[i][j] += x * y
        return out
```

## C++ 与 Java 的实现细节

先为右矩阵每行收集非零列。左矩阵的非零项只和右矩阵对应行的非零项相乘，跳过含零乘积。时间是读入两矩阵、初始化输出与实际非零乘积次数之和，索引空间与右矩阵行数及非零数成正比。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> multiply(vector<vector<int>>& mat1, vector<vector<int>>& mat2) {
        int m = mat1.size(), k = mat2.size(), n = mat2[0].size();
        vector<vector<int>> cols(k), out(m, vector<int>(n));
        for (int i = 0; i < k; i++)
            for (int j = 0; j < n; j++)
                if (mat2[i][j]) cols[i].push_back(j);
        for (int i = 0; i < m; i++)
            for (int x = 0; x < k; x++)
                if (mat1[i][x])
                    for (int j : cols[x])
                        out[i][j] += mat1[i][x] * mat2[x][j];
        return out;
    }
};
```

### Java

```java
class Solution {
    public int[][] multiply(int[][] mat1, int[][] mat2) {
        int m = mat1.length, k = mat2.length, n = mat2[0].length;
        int[][] cols = new int[k][], out = new int[m][n];
        for (int i = 0; i < k; i++) {
            int cnt = 0;
            for (int v : mat2[i])
                if (v != 0) cnt++;
            cols[i] = new int[cnt];
            for (int j = 0; j < n; j++)
                if (mat2[i][j] != 0) cols[i][--cnt] = j;
        }
        for (int i = 0; i < m; i++)
            for (int x = 0; x < k; x++)
                if (mat1[i][x] != 0)
                    for (int j : cols[x])
                        out[i][j] += mat1[i][x] * mat2[x][j];
        return out;
    }
}
```

## 本地复核

Python 3 通过 120 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
