# 240. 搜索二维矩阵 II

Hot 100 · 第 21 题 · 矩阵

中等 · 算法 · [原题](https://leetcode.cn/problems/search-a-2d-matrix-ii/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../48/README.md) · [下一题](../160/README.md)

判断目标整数是否出现在一个行有序、列也有序的矩阵中。

**数据范围与要求**　矩阵的行数和列数各为 1 到 300，元素和目标的绝对值不超过 10⁹。每行和每列分别有序，相邻两行的取值区间可以重叠。

Python 3 本次推荐[第三解](variant.py)。与内存击败率最高的版本相比，时间击败率高 11.62 个百分点，内存击败率低 69.37 个百分点。若优先内存，可看[对照解](alternative.py)。

C++ 本次推荐[基础解](solution.cpp)。与内存击败率最高的版本相比，时间击败率高 9.30 个百分点，内存击败率低 36.44 个百分点。若优先内存，可看[对照解](alternative.cpp)。

Java 本次推荐[对照解](Alternative.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix-ii/submissions/764027766/) | 130/130 | 153 ms | 41.86% | 25.2 MB | 66.70% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix-ii/submissions/764032625/) | 130/130 | 153 ms | 41.86% | 25.1 MB | 75.23% |
| [Python 3 · 第三解](variant.py) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix-ii/submissions/764235903/) | 130/130 | 151 ms | 53.49% | 25.4 MB | 5.86% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix-ii/submissions/764184891/) | 130/130 | 36 ms | 98.39% | 18.4 MB | 45.58% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix-ii/submissions/764235934/) | 130/130 | 43 ms | 89.08% | 18.2 MB | 82.02% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix-ii/submissions/764184937/) | 130/130 | 3 ms | 100.00% | 47.7 MB | 10.51% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix-ii/submissions/764235960/) | 130/130 | 3 ms | 100.00% | 47.5 MB | 43.01% |

</div>

## 从右上角逐行或逐列排除

从右上角开始。当前值过小时，它左侧整行都更小，向下移动。当前值过大时，它下方整列都更大，向左移动。

### 手推一例

输入为 `matrix = [[1,5,9],[2,6,10],[4,8,11]]`，`target = 8`。

输出 `true`。

从右上角的 9 出发。9 大于目标，排除最右列。5 和 6 依次小于目标，排除前两行。在第三行第二列找到 8。

### 为什么成立

每次比较至少排除当前候选矩形的一整行或一整列，且被排除区域中不可能有目标。最多向下 m 次、向左 n 次。

时间复杂度为 `O(m+n)`，辅助空间为 `O(1)`。

### 边界条件

与第 74 题不同，相邻行的数值范围可以重叠。直接展开成一维数组未必有序。

### 如何选解法

阶梯查找最多排除 m 行和 n 列，适合长宽接近的矩阵。只有少数几行、每行很长时，逐行二分只需 O(m log(n+1)) 次比较。若多行的值域互相重叠，无法像第 74 题那样先唯一确定目标行。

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

## Python 3 · 先对每行的左右边界做二分

最后一列小于目标的行可以跳过，第一列大于目标的行同样可排除。列有序使这两个边界能用二分找到。然后在剩余每一行里独立二分查找。若有 m 行、n 列、r 行需要检查，时间 O(log m+r log(n+1))，辅助空间 O(1)。

### Python 3 · 第三解

```python
from bisect import bisect_left, bisect_right
from operator import itemgetter


class Solution:
    def searchMatrix(self, matrix: list[list[int]], target: int) -> bool:
        lo = bisect_left(matrix, target, key=itemgetter(-1))
        hi = bisect_right(matrix, target, lo, key=itemgetter(0))
        for i in range(lo, hi):
            row = matrix[i]
            if row[bisect_left(row, target)] == target:
                return True
        return False
```

## C++ 与 Java 的实现细节

从右上角向左下角搜索，当前值过大时排除整列，过小时排除整行。时间 O(m+n)，额外空间 O(1)。

### C++ · 基础解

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

## C++ · 逐行二分并沿列收窄右端

若行首大于目标，下面所有行都可以跳过。否则在尚未被排除的列中寻找第一个不小于目标的值。若该值过大，由列有序可知后续各行也无需再查该列和它右边的列。时间上界 O(m log(n+1))，辅助空间 O(1)，适合行少列多的矩阵。

### C++ · 对照解

```cpp
class Solution {
public:
    bool searchMatrix(vector<vector<int>>& matrix, int target) {
        int end = matrix[0].size();
        for (int i = 0; i < matrix.size() && end > 0; i++) {
            if (matrix[i][0] > target) break;
            if (matrix[i][end - 1] < target) continue;
            int l = 0, r = end - 1;
            while (l < r) {
                int mid = (l + r) / 2;
                if (matrix[i][mid] < target)
                    l = mid + 1;
                else
                    r = mid;
            }
            if (matrix[i][l] == target) return true;
            end = l;
        }
        return false;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 逐行二分并沿列收窄右端

若行首大于目标，下面所有行都可以跳过。否则在尚未被排除的列中寻找第一个不小于目标的值。若该值过大，由列有序可知后续各行也无需再查该列和它右边的列。时间上界 O(m log(n+1))，辅助空间 O(1)，适合行少列多的矩阵。

### Java · 对照解

```java
class Solution {
    public boolean searchMatrix(int[][] matrix, int target) {
        int end = matrix[0].length;
        for (int i = 0; i < matrix.length && end > 0; i++) {
            if (matrix[i][0] > target) break;
            if (matrix[i][end - 1] < target) continue;
            int l = 0, r = end - 1;
            while (l < r) {
                int mid = (l + r) / 2;
                if (matrix[i][mid] < target)
                    l = mid + 1;
                else
                    r = mid;
            }
            if (matrix[i][l] == target) return true;
            end = l;
        }
        return false;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 213 组、Python 3 · 第三解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 2,310 组输入用于[专项测试](../check_ordered.py)。在 Hot 100 目录运行 `python3 -B check_ordered.py --only 240` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
