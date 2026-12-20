# 154. 寻找旋转排序数组中的最小值 II

困难 · 算法 · [原题](https://leetcode.cn/problems/find-minimum-in-rotated-sorted-array-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../153/README.md) · [下一题](../155/README.md)

从由非降数组旋转得到的序列中找出最小元素，允许重复值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/find-minimum-in-rotated-sorted-array-ii/submissions/764038555/) | 194/194 | 0 ms | 100.00% | 19.2 MB | 86.22% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 比较中点与右端点，重复时只收缩一格

中点较大时最小值一定落在其右侧，中点较小时保留左侧和中点。若与右端值相同，则只排除右端的一个副本。

### 为什么成立

无论中点与右端点的大小关系如何，缩短后的区间都保留至少一份最小值。相等时中点已经保存了与右端相同的值，删除右端安全。

时间复杂度为 `无重复时 O(log n)，最坏 O(n)`，辅助空间为 `O(1)`。

### 边界条件

含大量相同值时可能无法一次排除半段，因此最坏时间为线性。

### Python 3

```python
class Solution:
    def findMin(self, stock):
        lo, hi = 0, len(stock) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if stock[mid] < stock[hi]:
                hi = mid
            elif stock[mid] > stock[hi]:
                lo = mid + 1
            else:
                hi -= 1
        return stock[lo]
```

## C++ 与 Java 的实现细节

中点与右端相等时无法定位旋转断点，但保留中点就能安全删除右端的一份重复值。通常可二分缩小，最坏 O(n) 时间，O(1) 空间。

### C++

```cpp
class Solution {
public:
    int findMin(vector<int>& nums) {
        int l = 0, r = nums.size() - 1;
        while (l < r) {
            int m = (l + r) / 2;
            if (nums[m] > nums[r])
                l = m + 1;
            else if (nums[m] < nums[r])
                r = m;
            else
                r--;
        }
        return nums[l];
    }
};
```

### Java

```java
class Solution {
    public int findMin(int[] nums) {
        int l = 0, r = nums.length - 1;
        while (l < r) {
            int m = (l + r) / 2;
            if (nums[m] > nums[r])
                l = m + 1;
            else if (nums[m] < nums[r])
                r = m;
            else
                r--;
        }
        return nums[l];
    }
}
```

## 本地复核

Python 3 通过 2 + 70 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
