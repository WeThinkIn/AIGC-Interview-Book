# 240. 搜索二维矩阵 II

中等 · 算法 · [原题](https://leetcode.cn/problems/search-a-2d-matrix-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../239/README.md) · [下一题](../241/README.md)

矩阵各行从左到右递增，各列从上到下递增，判断目标是否存在。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比相同，内存击败百分比更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix-ii/submissions/764027766/) | 130/130 | 153 ms | 41.86% | 25.2 MB | 66.70% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix-ii/submissions/764032625/) | 130/130 | 153 ms | 41.86% | 25.1 MB | 75.23% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从右上角逐行或逐列排除

从右上角开始。当前值过小时，它左侧整行都更小，向下移动。当前值过大时，它下方整列都更大，向左移动。

### 为什么成立

每次比较至少排除当前候选矩形的一整行或一整列，且被排除区域中不可能有目标。最多向下 m 次、向左 n 次。

时间复杂度为 `O(m+n)`，辅助空间为 `O(1)`。

### 边界条件

与第 74 题不同，相邻行的数值范围可以重叠。直接展开成一维数组未必有序。

### Python 3 · 基础解

```python
class Solution:
    def searchMatrix(self, matrix: list[list[int]], target: int) -> bool:
        i, j = 0, len(matrix[0]) - 1
        while i < len(matrix) and j >= 0:
            x = matrix[i][j]
            if x == target:
                return True
            if x < target:
                i += 1
            else:
                j -= 1
        return False
```

## 按行二分并缩小可选列范围

逐行做二分搜索。当前行首个大于目标的元素所在列以及更右的所有列，下一行都不再需要检查。

每行二分前确认尚未排除的末项不小于目标，所以插入点一定在有效下标范围内。按列递增可安全缩短后续搜索区间。

时间为 O(m log(n+1))，辅助空间为 O(1)。m 表示行数，n 表示列数。单行搜索可调用内建二分，接近正方形时阶梯搜索的渐近上界更好。

### Python 3 · 对照解

```python
from bisect import bisect_left


class Solution:
    def searchMatrix(self, matrix, target):
        end = len(matrix[0])
        for row in matrix:
            if row[0] > target:
                break
            if row[end - 1] < target:
                continue
            end = bisect_left(row, target, 0, end)
            if row[end] == target:
                return True
            if not end:
                break
        return False
```

## C++ 与 Java 的实现细节

从右上角向左下角搜索，当前值过大时排除整列，过小时排除整行。时间 O(m+n)，额外空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool searchMatrix(vector<vector<int>>& matrix, int target) {
        int i = 0, j = matrix[0].size() - 1;
        while (i < matrix.size() && j >= 0) {
            int x = matrix[i][j];
            if (x == target) return true;
            if (x > target)
                --j;
            else
                ++i;
        }
        return false;
    }
};
```

### Java

```java
class Solution {
    public boolean searchMatrix(int[][] matrix, int target) {
        int i = 0, j = matrix[0].length - 1;
        while (i < matrix.length && j >= 0) {
            int x = matrix[i][j];
            if (x == target)
                return true;
            if (x > target)
                --j;
            else
                ++i;
        }
        return false;
    }
}
```

## 本地复核

基础解 通过 2 + 45 组、对照解 通过 2 + 213 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
