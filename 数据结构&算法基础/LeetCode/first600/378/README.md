# 378. 有序矩阵中第 K 小的元素

中等 · 算法 · [原题](https://leetcode.cn/problems/kth-smallest-element-in-a-sorted-matrix/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../377/README.md) · [下一题](../379/README.md)

在行列均非降序的方阵中找到按重复次数计数的第 k 小值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/kth-smallest-element-in-a-sorted-matrix/submissions/764046517/) | 87/87 | 0 ms | 100.00% | 22.4 MB | 99.49% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 值域二分与阶梯计数

二分候选值。从右上角起，每行向左退到最后一个不大于候选值的位置，把这一段的数量加到总数中。

### 为什么成立

列也有序，因此下一行的有效右边界只会左移，整轮计数仅走线性步数。累计数量首次达到 k 的最小整数恰为第 k 小值。

时间复杂度为 `O(n log(V+1))，V 为最大值与最小值之差`，辅助空间为 `O(1)`。

### 边界条件

计数等于 k 时仍要保留中点并继续向左收缩，防止中点恰好处在两个矩阵取值之间。

### Python 3

```python
class Solution:
    def kthSmallest(self, matrix, k):
        n = len(matrix)
        lo, hi = matrix[0][0], matrix[-1][-1]
        while lo < hi:
            mid = (lo + hi) // 2
            j = n - 1
            count = 0
            for row in matrix:
                while j >= 0 and row[j] > mid:
                    j -= 1
                count += j + 1
            if count >= k:
                hi = mid
            else:
                lo = mid + 1
        return lo
```

## C++ 与 Java 的实现细节

在值域内二分答案。每轮从左下角开始，若当前值不大于中点就一次计入这列上方所有元素，否则上移。寻找计数首次达到 k 的值可以正确处理重复数。值域宽度为 R 时耗时 O(n log(R+1))，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int kthSmallest(vector<vector<int>>& matrix, int k) {
        int n = matrix.size(), lo = matrix[0][0], hi = matrix[n - 1][n - 1];
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2, i = n - 1, j = 0, count = 0;
            while (i >= 0 && j < n) {
                if (matrix[i][j] <= mid) {
                    count += i + 1;
                    j++;
                } else
                    i--;
            }
            if (count >= k)
                hi = mid;
            else
                lo = mid + 1;
        }
        return lo;
    }
};
```

### Java

```java
class Solution {
    public int kthSmallest(int[][] matrix, int k) {
        int n = matrix.length, lo = matrix[0][0], hi = matrix[n - 1][n - 1];
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2, i = n - 1, j = 0, count = 0;
            while (i >= 0 && j < n) {
                if (matrix[i][j] <= mid) {
                    count += i + 1;
                    j++;
                } else
                    i--;
            }
            if (count >= k)
                hi = mid;
            else
                lo = mid + 1;
        }
        return lo;
    }
}
```

## 本地复核

Python 3 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
