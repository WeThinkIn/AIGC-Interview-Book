# 59. 螺旋矩阵 II

中等 · 算法 · [原题](https://leetcode.cn/problems/spiral-matrix-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../58/README.md) · [下一题](../60/README.md)

从左上角出发，按顺时针螺旋顺序向方阵填入 1 到 n²。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/spiral-matrix-ii/submissions/764034860/) | 20/20 | 0 ms | 100.00% | 19.3 MB | 9.97% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 每条边只写起点，终点留给下一条边

每层由最小和最大坐标确定。依次填上、右、下、左四条边，各边都不填自己的终点，最后收缩到内部方阵。

### 为什么成立

每个角只属于从该角出发的边，因此四个边段互不重叠又完整覆盖外圈。内圈重复同样的过程。

时间复杂度为 `O(n²)`，辅助空间为 `O(1)，不含输出矩阵`。

### 边界条件

奇数阶矩阵最后还剩一个中心格。n 等于 1 时应直接填入 1。

### Python 3

```python
class Solution:
    def generateMatrix(self, n: int) -> list[list[int]]:
        matrix = [[0] * n for _ in range(n)]
        a, b, value = 0, n - 1, 1
        while a < b:
            for col in range(a, b):
                matrix[a][col] = value
                value += 1
            for row in range(a, b):
                matrix[row][b] = value
                value += 1
            for col in range(b, a, -1):
                matrix[b][col] = value
                value += 1
            for row in range(b, a, -1):
                matrix[row][a] = value
                value += 1
            a += 1
            b -= 1
        if a == b:
            matrix[a][a] = value
        return matrix
```

## C++ 与 Java 的实现细节

按外圈到内圈顺时针写入。每条边跳过已经填入的拐角，奇数阶的中心格只写一次。时间 O(n²)，不计结果空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> generateMatrix(int n) {
        vector<vector<int>> a(n, vector<int>(n));
        int value = 1;
        for (int lo = 0, hi = n - 1; lo <= hi; lo++, hi--) {
            for (int j = lo; j <= hi; j++) a[lo][j] = value++;
            for (int i = lo + 1; i <= hi; i++) a[i][hi] = value++;
            if (lo == hi) break;
            for (int j = hi - 1; j >= lo; j--) a[hi][j] = value++;
            for (int i = hi - 1; i > lo; i--) a[i][lo] = value++;
        }
        return a;
    }
};
```

### Java

```java
class Solution {
    public int[][] generateMatrix(int n) {
        int[][] a = new int[n][n];
        int value = 1;
        for (int lo = 0, hi = n - 1; lo <= hi; lo++, hi--) {
            for (int j = lo; j <= hi; j++) a[lo][j] = value++;
            for (int i = lo + 1; i <= hi; i++) a[i][hi] = value++;
            if (lo == hi)
                break;
            for (int j = hi - 1; j >= lo; j--) a[hi][j] = value++;
            for (int i = hi - 1; i > lo; i--) a[i][lo] = value++;
        }
        return a;
    }
}
```

## 本地复核

Python 3 通过 2 + 20 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
