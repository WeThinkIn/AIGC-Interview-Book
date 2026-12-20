# 74. 搜索二维矩阵

中等 · 算法 · [原题](https://leetcode.cn/problems/search-a-2d-matrix/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../73/README.md) · [下一题](../75/README.md)

每行有序且下一行首元素大于上一行末元素，判断矩阵中是否包含目标。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix/submissions/764029636/) | 133/133 | 0 ms | 100.00% | 19.2 MB | 82.55% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix/submissions/764170386/) | 133/133 | 0 ms | 100.00% | 12.9 MB | 98.65% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix/submissions/764170432/) | 133/133 | 0 ms | 100.00% | 43.4 MB | 27.82% |

</div>

## 把矩阵看成虚拟有序数组

对区间 [0,mn) 做二分，不实际展开矩阵。虚拟下标 mid 通过整除列数和取余还原为行列坐标。

### 为什么成立

行内有序和行间严格分离同时成立，行优先读出的序列整体有序。二分结束时第一个不小于目标的位置是唯一可能的命中点。

时间复杂度为 `O(log(mn))`，辅助空间为 `O(1)`。

### 边界条件

边界可能等于 mn，访问矩阵前应先判越界。只有行列分别有序时应采用第 240 题的排除法。

### Python 3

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

## C++ 与 Java 的实现细节

行间也严格有序，可以把整个矩阵看作连续有序数组，以商和余数映射回行列。时间 O(log(mn))，空间 O(1)。

### C++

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

### Java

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

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
