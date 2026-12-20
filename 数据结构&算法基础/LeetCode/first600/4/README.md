# 4. 寻找两个正序数组的中位数

困难 · 算法 · [原题](https://leetcode.cn/problems/median-of-two-sorted-arrays/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../3/README.md) · [下一题](../5/README.md)

两个升序数组总长度非零，求合并后的中位数，不能线性扫描完整输入。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/median-of-two-sorted-arrays/submissions/764029823/) | 2099/2099 | 0 ms | 100.00% | 19.4 MB | 27.37% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/median-of-two-sorted-arrays/submissions/764166748/) | 2099/2099 | 0 ms | 100.00% | 92.9 MB | 73.63% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/median-of-two-sorted-arrays/submissions/764166817/) | 2099/2099 | 1 ms | 100.00% | 47.8 MB | 93.60% |

</div>

## 二分较短数组的分割位置

在短数组选左侧长度 i，另一个数组的左侧长度 j 随之确定，使左半边恰好有总数的一半向上取整。比较两个切口两侧的四个值，判断是否交叉有序。

### 为什么成立

左侧最大值不超过右侧最小值时，切口把全部数分为有序的两半。若短数组左边最大值越过另一边右界，i 必须减小，反向越界则增大 i。奇数取左侧最大值，偶数取两侧边界平均值。

时间复杂度为 `O(1 + log(min(m,n)+1)) 次比较`，辅助空间为 `O(1)`。

### 边界条件

切口可以落在数组两端，空侧用正负无穷代替。短数组为空时只需一次边界检查，两个数组不能同时为空。

### Python 3

```python
class Solution:
    def findMedianSortedArrays(self, nums1, nums2):
        if len(nums1) > len(nums2):
            nums1, nums2 = nums2, nums1
        m, n = len(nums1), len(nums2)
        half = (m + n + 1) // 2
        lo, hi = 0, m
        while lo <= hi:
            i = (lo + hi) // 2
            j = half - i
            a = nums1[i - 1] if i else float("-inf")
            b = nums1[i] if i < m else float("inf")
            c = nums2[j - 1] if j else float("-inf")
            d = nums2[j] if j < n else float("inf")
            if a > d:
                hi = i - 1
            elif c > b:
                lo = i + 1
            elif (m + n) % 2:
                return float(max(a, c))
            else:
                return (max(a, c) + min(b, d)) / 2
```

## C++ 与 Java 的实现细节

在短数组上二分分割位置，另一侧用左半段总长度推出。检查左右边界交叉有序后即可求中位数，先转成浮点数再相加。时间 O(log(min(m,n)+1))，空间 O(1)。

### C++

```cpp
class Solution {
public:
    double findMedianSortedArrays(vector<int>& nums1, vector<int>& nums2) {
        if (nums1.size() > nums2.size()) return findMedianSortedArrays(nums2, nums1);
        int m = nums1.size(), n = nums2.size(), lo = 0, hi = m;
        while (lo <= hi) {
            int i = (lo + hi) / 2, j = (m + n + 1) / 2 - i;
            int a = i ? nums1[i - 1] : INT_MIN, b = i < m ? nums1[i] : INT_MAX;
            int c = j ? nums2[j - 1] : INT_MIN, d = j < n ? nums2[j] : INT_MAX;
            if (a > d)
                hi = i - 1;
            else if (c > b)
                lo = i + 1;
            else
                return (m + n) % 2 ? max(a, c) : (double(max(a, c)) + min(b, d)) / 2;
        }
        return 0;
    }
};
```

### Java

```java
class Solution {
    public double findMedianSortedArrays(int[] nums1, int[] nums2) {
        if (nums1.length > nums2.length)
            return findMedianSortedArrays(nums2, nums1);
        int m = nums1.length, n = nums2.length, lo = 0, hi = m;
        while (lo <= hi) {
            int i = (lo + hi) / 2, j = (m + n + 1) / 2 - i;
            int a = i > 0 ? nums1[i - 1] : Integer.MIN_VALUE,
                b = i < m ? nums1[i] : Integer.MAX_VALUE;
            int c = j > 0 ? nums2[j - 1] : Integer.MIN_VALUE,
                d = j < n ? nums2[j] : Integer.MAX_VALUE;
            if (a > d)
                hi = i - 1;
            else if (c > b)
                lo = i + 1;
            else
                return (m + n) % 2 == 1 ? Math.max(a, c)
                                        : ((double) Math.max(a, c) + Math.min(b, d)) / 2;
        }
        throw new IllegalArgumentException();
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
