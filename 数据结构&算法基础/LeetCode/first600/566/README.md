# 566. 重塑矩阵

简单 · 算法 · [原题](https://leetcode.cn/problems/reshape-the-matrix/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../565/README.md) · [下一题](../567/README.md)

将矩阵按行主序重排成指定形状，无法重排时返回原矩阵。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/reshape-the-matrix/submissions/764148148/) | 57/57 | 1 ms | 47.18% | 19.7 MB | 56.15% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/reshape-the-matrix/submissions/764161766/) | 57/57 | 0 ms | 100.00% | 19.5 MB | 98.34% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 流式读取矩阵并按新列数分段

先检查元素总数，再把原矩阵各行接成一个迭代器，每次从中取 c 个元素生成新行。

### 为什么成立

每次建立一行都接着上次的末尾，全部 r 行依次覆盖原矩阵的所有元素，读取顺序没有改变。

时间复杂度为 `O(mn)`，辅助空间为 `O(1)，不计输出`。

### 边界条件

总元素数不等时直接返回。无需把所有元素先复制成一维数组。

### Python 3 · 基础解

```python
from itertools import chain, islice


class Solution:
    def matrixReshape(self, mat, r, c):
        if len(mat) * len(mat[0]) != r * c:
            return mat
        it = chain.from_iterable(mat)
        return [list(islice(it, c)) for _ in range(r)]
```

## 先按行展开，再按固定列宽切片

先将原矩阵按行连接到一维列表，再每隔目标列数切出一行。

展开与切分都保持原有线性顺序，元素总量相等时恰得到目标行数。

时间为 O(mn)，辅助空间为 O(mn)，不计结果。总元素数不等时直接返回原矩阵。额外的一维列表可以换取批量切片的便利。

### Python 3 · 对照解

```python
from itertools import chain


class Solution:
    def matrixReshape(self, mat, r, c):
        if len(mat) * len(mat[0]) != r * c:
            return mat
        flat = list(chain.from_iterable(mat))
        return [flat[i : i + c] for i in range(0, len(flat), c)]
```

## C++ 与 Java 的实现细节

先检查新旧元素总数。按行展开后，同一线性下标在两个形状中的坐标可分别用除法和余数求得。时间 O(mn)，除返回矩阵外空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> matrixReshape(vector<vector<int>>& mat, int r, int c) {
        int m = mat.size(), n = mat[0].size();
        if (m * n != r * c) return mat;
        vector<vector<int>> out(r, vector<int>(c));
        for (int i = 0; i < m * n; i++)
            out[i / c][i % c] = mat[i / n][i % n];
        return out;
    }
};
```

### Java

```java
class Solution {
    public int[][] matrixReshape(int[][] mat, int r, int c) {
        int m = mat.length, n = mat[0].length;
        if (m * n != r * c) return mat;
        int[][] out = new int[r][c];
        for (int i = 0; i < m * n; i++)
            out[i / c][i % c] = mat[i / n][i % n];
        return out;
    }
}
```

## 本地复核

基础解 通过 2 + 50 组、对照解 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
