# 48. 旋转图像

中等 · 算法 · [原题](https://leetcode.cn/problems/rotate-image/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../47/README.md) · [下一题](../49/README.md)

把 n 阶方阵原地顺时针旋转 90 度。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/rotate-image/submissions/764027716/) | 21/21 | 0 ms | 100.00% | 19 MB | 84.95% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/rotate-image/submissions/764169224/) | 21/21 | 0 ms | 100.00% | 9.8 MB | 100.00% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/rotate-image/submissions/764169288/) | 21/21 | 0 ms | 100.00% | 43.1 MB | 58.43% |

</div>

## 先上下翻转，再对主对角线转置

先把行序倒置，再交换主对角线下方每个元素与其对称位置的元素。每对只交换一次。

### 为什么成立

原坐标 (i,j) 首先变成 (n−1−i,j)，再转置为 (j,n−1−i)，恰好是顺时针旋转的目标坐标。

时间复杂度为 `O(n²)`，辅助空间为 `O(1)`。

### 边界条件

如果先转置再上下翻转，得到逆时针旋转。主对角线无需交换，遍历整个方阵会把每对位置换回去。

### Python 3

```python
class Solution:
    def rotate(self, matrix: list[list[int]]) -> None:
        matrix.reverse()
        for i in range(len(matrix)):
            for j in range(i):
                matrix[i][j], matrix[j][i] = matrix[j][i], matrix[i][j]
```

## C++ 与 Java 的实现细节

每层选择上边除末端以外的格子，依次把左、下、右、上四个对称位置循环搬移。每个非中心元素恰好被处理一次，时间 O(n²)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    void rotate(vector<vector<int>>& matrix) {
        int n = matrix.size();
        for (int i = 0; i < n / 2; ++i)
            for (int j = i; j < n - 1 - i; ++j) {
                int r = n - 1 - i, c = n - 1 - j, x = matrix[i][j];
                matrix[i][j] = matrix[c][i];
                matrix[c][i] = matrix[r][c];
                matrix[r][c] = matrix[j][r];
                matrix[j][r] = x;
            }
    }
};
```

### Java

```java
class Solution {
    public void rotate(int[][] matrix) {
        int n = matrix.length;
        for (int i = 0; i < n / 2; ++i)
            for (int j = i; j < n - 1 - i; ++j) {
                int r = n - 1 - i, c = n - 1 - j, x = matrix[i][j];
                matrix[i][j] = matrix[c][i];
                matrix[c][i] = matrix[r][c];
                matrix[r][c] = matrix[j][r];
                matrix[j][r] = x;
            }
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
