# 74. 搜索二维矩阵

Hot 100 · 第 64 题 · 二分查找

中等 · 算法 · [原题](https://leetcode.cn/problems/search-a-2d-matrix/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../35/README.md) · [下一题](../34/README.md)

在按行展开后整体有序的矩阵中查找目标值，返回它是否存在。

**数据范围与要求**　行数和列数各为 1 到 100。元素与目标的绝对值不超过 10,000。行内非递减，下一行首项严格大于上一行末项。要求 O(log(mn)) 时间。

Python 3 本次推荐[基础解](main.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[基础解](Solution.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix/submissions/764029636/) | 133/133 | 0 ms | 100.00% | 19.2 MB | 82.55% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix/submissions/764233002/) | 133/133 | 0 ms | 100.00% | 19.2 MB | 66.39% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix/submissions/764170386/) | 133/133 | 0 ms | 100.00% | 12.9 MB | 98.65% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix/submissions/764233050/) | 133/133 | 0 ms | 100.00% | 13 MB | 83.45% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix/submissions/764170432/) | 133/133 | 0 ms | 100.00% | 43.4 MB | 27.82% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix/submissions/764233118/) | 133/133 | 0 ms | 100.00% | 43.4 MB | 27.80% |

</div>

## 把矩阵看成虚拟有序数组

对区间 [0,mn) 做二分，不实际展开矩阵。虚拟下标 mid 通过整除列数和取余还原为行列坐标。

### 手推一例

输入为 `matrix = [[1,2,5],[8,10,12]]`，`target = 7`。

输出 `false`。

第一行的末项 5 小于目标，下一行的首项 8 已大于目标。7 落在两行之间的空隙，候选行内也查不到。

### 为什么成立

行内有序和行间严格分离同时成立，行优先读出的序列整体有序。二分结束时第一个不小于目标的位置是唯一可能的命中点。

时间复杂度为 `O(log(mn))`，辅助空间为 `O(1)`。

### 边界条件

边界可能等于 mn，访问矩阵前应先判越界。只有行列分别有序时应采用第 240 题的排除法。

### 如何选解法

相邻两行之间也严格有序，所以可以用一个虚拟下标完成二分，或先按行末定位再在行内二分。两者都满足 O(log(mn)) 时间。若只保证每行、每列分别递增，跨行顺序就可能失效，需要改用第 240 题的查找方式。

### Python 3 · 基础解

```python
class Solution:
    def searchMatrix(self, matrix, target):
        n = len(matrix[0])
        lo, hi = 0, len(matrix) * n
        while lo < hi:
            mid = (lo + hi) // 2
            if matrix[mid // n][mid % n] < target:
                lo = mid + 1
            else:
                hi = mid
        return lo < len(matrix) * n and matrix[lo // n][lo % n] == target
```

## Python 3 · 先定位候选行，再在行内二分

每一行的第一个数严格大于上一行的最后一个数。找到行尾不小于目标的第一行后，之前各行太小，之后各行太大。如果目标落在两行之间，第二次查找也会正确返回失败。时间 O(log(m+1)+log(n+1))，辅助空间 O(1)。

### Python 3 · 对照解

```python
from bisect import bisect_left
from operator import itemgetter


class Solution:
    def searchMatrix(self, matrix, target):
        i = bisect_left(matrix, target, key=itemgetter(-1))
        if i == len(matrix):
            return False
        row = matrix[i]
        j = bisect_left(row, target)
        return row[j] == target
```

## C++ 与 Java 的实现细节

行间也严格有序，可以把整个矩阵看作连续有序数组，以商和余数映射回行列。时间 O(log(mn))，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    bool searchMatrix(vector<vector<int>>& matrix, int target) {
        int n = matrix[0].size(), lo = 0, hi = matrix.size() * n;
        while (lo < hi) {
            int mid = (lo + hi) / 2, x = matrix[mid / n][mid % n];
            if (x < target)
                lo = mid + 1;
            else if (x > target)
                hi = mid;
            else
                return true;
        }
        return false;
    }
};
```

## C++ · 先定位候选行，再在行内二分

每一行的第一个数严格大于上一行的最后一个数。找到行尾不小于目标的第一行后，之前各行太小，之后各行太大。如果目标落在两行之间，第二次查找也会正确返回失败。时间 O(log(m+1)+log(n+1))，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    bool searchMatrix(vector<vector<int>>& matrix, int target) {
        int lo = 0, hi = matrix.size(), n = matrix[0].size();
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (matrix[mid][n - 1] < target)
                lo = mid + 1;
            else
                hi = mid;
        }
        if (lo == matrix.size()) return false;
        int row = lo;
        lo = 0;
        hi = n - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (matrix[row][mid] < target)
                lo = mid + 1;
            else
                hi = mid;
        }
        return matrix[row][lo] == target;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public boolean searchMatrix(int[][] matrix, int target) {
        int n = matrix[0].length, lo = 0, hi = matrix.length * n;
        while (lo < hi) {
            int mid = (lo + hi) / 2, x = matrix[mid / n][mid % n];
            if (x < target)
                lo = mid + 1;
            else if (x > target)
                hi = mid;
            else
                return true;
        }
        return false;
    }
}
```

## Java · 先定位候选行，再在行内二分

每一行的第一个数严格大于上一行的最后一个数。找到行尾不小于目标的第一行后，之前各行太小，之后各行太大。如果目标落在两行之间，第二次查找也会正确返回失败。时间 O(log(m+1)+log(n+1))，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public boolean searchMatrix(int[][] matrix, int target) {
        int lo = 0, hi = matrix.length, n = matrix[0].length;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (matrix[mid][n - 1] < target)
                lo = mid + 1;
            else
                hi = mid;
        }
        if (lo == matrix.length) return false;
        int row = lo;
        lo = 0;
        hi = n - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (matrix[row][mid] < target)
                lo = mid + 1;
            else
                hi = mid;
        }
        return matrix[row][lo] == target;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 1,939 组输入用于[专项测试](../check_ordered.py)。在 Hot 100 目录运行 `python3 -B check_ordered.py --only 74` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
