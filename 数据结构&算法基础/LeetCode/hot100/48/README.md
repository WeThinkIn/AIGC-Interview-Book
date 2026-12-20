# 48. 旋转图像

Hot 100 · 第 20 题 · 矩阵

中等 · 算法 · [原题](https://leetcode.cn/problems/rotate-image/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../54/README.md) · [下一题](../240/README.md)

将方阵顺时针旋转 90 度。

**数据范围与要求**　输入是边长 1 到 20 的方阵，元素在 −1,000 到 1,000 之间。必须原地完成，不另建结果矩阵。

Python 3 本次推荐[基础解](main.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[对照解](Alternative.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/rotate-image/submissions/764027716/) | 21/21 | 0 ms | 100.00% | 19 MB | 84.95% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/rotate-image/submissions/764231843/) | 21/21 | 0 ms | 100.00% | 19.2 MB | 36.98% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/rotate-image/submissions/764169224/) | 21/21 | 0 ms | 100.00% | 9.8 MB | 100.00% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/rotate-image/submissions/764231886/) | 21/21 | 0 ms | 100.00% | 9.9 MB | 93.85% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/rotate-image/submissions/764169288/) | 21/21 | 0 ms | 100.00% | 43.1 MB | 58.43% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/rotate-image/submissions/764231934/) | 21/21 | 0 ms | 100.00% | 42.9 MB | 80.29% |

</div>

## 先上下翻转，再对主对角线转置

先把行序倒置，再交换主对角线下方每个元素与其对称位置的元素。每对只交换一次。

### 手推一例

输入为 `matrix = [[1,2],[3,4]]`。

原地修改后的 matrix `[[3,1],[4,2]]`。

上下翻转后得到两行 [3,4] 和 [1,2]，再交换对角线两侧的 4 与 1。原本在左上角的 1 正好移到右上角。

### 为什么成立

原坐标 (i,j) 首先变成 (n−1−i,j)，再转置为 (j,n−1−i)，恰好是顺时针旋转的目标坐标。

时间复杂度为 `O(n²)`，辅助空间为 `O(1)`。

### 边界条件

如果先转置再上下翻转，得到逆时针旋转。主对角线无需交换，遍历整个方阵会把每对位置换回去。

### 如何选解法

转置配合翻转的优势是每轮交换都很简单。按四个对称位置轮换时可以直接把元素送到终点。两种方案都可原地完成，旋转之后输入仍是同一个矩阵。把整个矩阵复制一份再写回会违背本题的空间约束。

### Python 3 · 基础解

```python
class Solution:
    def rotate(self, matrix: list[list[int]]) -> None:
        matrix.reverse()
        for i in range(len(matrix)):
            for j in range(i):
                matrix[i][j], matrix[j][i] = matrix[j][i], matrix[i][j]
```

## Python 3 · 逐层轮换四个对称位置

一次顺时针旋转会将 (i,j) 送到 (j,n−1−i)。沿这一映射连续走四步恰好回到原位。每层只从上边开始，跳过最右端角点，避免重复处理同一组。时间 O(n²)，辅助空间 O(1)。

### Python 3 · 对照解

```python
class Solution:
    def rotate(self, matrix: list[list[int]]) -> None:
        n = len(matrix)
        for i in range(n // 2):
            r = n - 1 - i
            for j in range(i, r):
                c = n - 1 - j
                saved = matrix[i][j]
                matrix[i][j] = matrix[c][i]
                matrix[c][i] = matrix[r][c]
                matrix[r][c] = matrix[j][r]
                matrix[j][r] = saved
```

## C++ 与 Java 的实现细节

每层选择上边除末端以外的格子，依次把左、下、右、上四个对称位置循环搬移。每个非中心元素恰好被处理一次，时间 O(n²)，空间 O(1)。

### C++ · 基础解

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

## C++ · 先上下翻转再沿主对角线交换

上下翻转将 (i,j) 送到 (n−1−i,j)，转置后变成 (j,n−1−i)，恰为顺时针旋转的终点。只处理对角线一侧，避免重复交换。时间 O(n²)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    void rotate(vector<vector<int>>& matrix) {
        reverse(matrix.begin(), matrix.end());
        for (int i = 1; i < matrix.size(); i++)
            for (int j = 0; j < i; j++)
                swap(matrix[i][j], matrix[j][i]);
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 先上下翻转再沿主对角线交换

上下翻转将 (i,j) 送到 (n−1−i,j)，转置后变成 (j,n−1−i)，恰为顺时针旋转的终点。只处理对角线一侧，避免重复交换。时间 O(n²)，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public void rotate(int[][] matrix) {
        int n = matrix.length;
        for (int i = 0; i < n / 2; i++) {
            int[] temp = matrix[i];
            matrix[i] = matrix[n - 1 - i];
            matrix[n - 1 - i] = temp;
        }
        for (int i = 1; i < n; i++)
            for (int j = 0; j < i; j++) {
                int t = matrix[i][j];
                matrix[i][j] = matrix[j][i];
                matrix[j][i] = t;
            }
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 20 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 48` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
