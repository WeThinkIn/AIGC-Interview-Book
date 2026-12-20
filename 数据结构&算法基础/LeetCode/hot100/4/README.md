# 4. 寻找两个正序数组的中位数

Hot 100 · 第 68 题 · 二分查找

困难 · 算法 · [原题](https://leetcode.cn/problems/median-of-two-sorted-arrays/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../153/README.md) · [下一题](../20/README.md)

求两个有序数组合并后的中位数。

**数据范围与要求**　两个升序数组各有 0 到 1,000 项，合计至少一项。元素的绝对值不超过 10⁶。要求 O(log(m+n)) 时间，偶数长度要取中间两项的平均值。

Python 3 本次推荐[基础解](main.py)。与内存击败率最高的版本相比，时间击败率高 72.68 个百分点，内存击败率低 67.84 个百分点。若优先内存，可看[对照解](variant.py)。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/median-of-two-sorted-arrays/submissions/764029823/) | 2099/2099 | 0 ms | 100.00% | 19.4 MB | 27.37% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/median-of-two-sorted-arrays/submissions/764228878/) | 2099/2099 | 4 ms | 27.32% | 19.2 MB | 95.20% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/median-of-two-sorted-arrays/submissions/764166748/) | 2099/2099 | 0 ms | 100.00% | 92.9 MB | 73.63% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/median-of-two-sorted-arrays/submissions/764228948/) | 2099/2099 | 2 ms | 22.46% | 92.9 MB | 73.37% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/median-of-two-sorted-arrays/submissions/764166817/) | 2099/2099 | 1 ms | 100.00% | 47.8 MB | 93.60% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/median-of-two-sorted-arrays/submissions/764229046/) | 2099/2099 | 2 ms | 36.47% | 48 MB | 62.44% |

</div>

## 二分较短数组的分割位置

在短数组选左侧长度 i，另一个数组的左侧长度 j 随之确定，使左半边恰好有总数的一半向上取整。比较两个切口两侧的四个值，判断是否交叉有序。

### 手推一例

输入为 `nums1 = [1,6]`，`nums2 = [2,3,4,8]`。

输出 `3.5`。

短数组取左侧一项，长数组取左侧两项。左半边最大值为 3，右半边最小值为 4，两个切口都满足交叉有序。总长度为偶数，取两者平均值 3.5。

### 为什么成立

左侧最大值不超过右侧最小值时，切口把全部数分为有序的两半。若短数组左边最大值越过另一边右界，i 必须减小，反向越界则增大 i。奇数取左侧最大值，偶数取两侧边界平均值。

时间复杂度为 `O(1 + log(min(m,n)+1)) 次比较`，辅助空间为 `O(1)`。

### 边界条件

切口可以落在数组两端，空侧用正负无穷代替。短数组为空时只需一次边界检查，两个数组不能同时为空。

### 如何选解法

在较短数组上二分切点，时间上界为 O(log(min(m,n)+1)) 加上常数边界处理。按第 k 小查询的做法每次删除一段不可能包含答案的前缀，也能做到对数级。完整合并两个数组至少要读写 m+n 个元素，不满足这里的时间要求。

### Python 3 · 基础解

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

## Python 3 · 用第 k 小查询逐次排除前缀

每轮比较两数组剩余部分各自前 k/2 个数的末项，若不足则取到末尾。较小一侧的这段前缀可安排在第 k 个数之前，删除它并从 k 中扣掉对应长度。每轮至少将 k 减半到向上取整，或直接耗尽一边。总长度为偶数时取中间两个秩的平均值。时间 O(log(m+n))，辅助空间 O(1)。

### Python 3 · 对照解

```python
class Solution:
    def findMedianSortedArrays(self, nums1, nums2):
        m, n = len(nums1), len(nums2)

        def kth(k):
            i = j = 0
            while True:
                if i == m:
                    return nums2[j + k - 1]
                if j == n:
                    return nums1[i + k - 1]
                if k == 1:
                    return min(nums1[i], nums2[j])
                x = min(m, i + k // 2)
                y = min(n, j + k // 2)
                if nums1[x - 1] <= nums2[y - 1]:
                    k -= x - i
                    i = x
                else:
                    k -= y - j
                    j = y

        k = (m + n + 1) // 2
        if (m + n) % 2:
            return float(kth(k))
        return (kth(k) + kth(k + 1)) / 2
```

## C++ 与 Java 的实现细节

在短数组上二分分割位置，另一侧用左半段总长度推出。检查左右边界交叉有序后即可求中位数，先转成浮点数再相加。时间 O(log(min(m,n)+1))，空间 O(1)。

### C++ · 基础解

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

## C++ · 用第 k 小查询逐次排除前缀

每轮比较两数组剩余部分各自前 k/2 个数的末项，若不足则取到末尾。较小一侧的这段前缀可安排在第 k 个数之前，删除它并从 k 中扣掉对应长度。每轮至少将 k 减半到向上取整，或直接耗尽一边。总长度为偶数时取中间两个秩的平均值。时间 O(log(m+n))，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
    int kth(const vector<int>& a, const vector<int>& b, int k) {
        int i = 0, j = 0, m = a.size(), n = b.size();
        while (true) {
            if (i == m) return b[j + k - 1];
            if (j == n) return a[i + k - 1];
            if (k == 1) return min(a[i], b[j]);
            int x = min(m, i + k / 2), y = min(n, j + k / 2);
            if (a[x - 1] <= b[y - 1]) {
                k -= x - i;
                i = x;
            } else {
                k -= y - j;
                j = y;
            }
        }
    }

public:
    double findMedianSortedArrays(vector<int>& nums1, vector<int>& nums2) {
        int n = nums1.size() + nums2.size(), k = (n + 1) / 2;
        double x = kth(nums1, nums2, k);
        if (n % 2 == 1) return x;
        return (x + kth(nums1, nums2, k + 1)) / 2;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 用第 k 小查询逐次排除前缀

每轮比较两数组剩余部分各自前 k/2 个数的末项，若不足则取到末尾。较小一侧的这段前缀可安排在第 k 个数之前，删除它并从 k 中扣掉对应长度。每轮至少将 k 减半到向上取整，或直接耗尽一边。总长度为偶数时取中间两个秩的平均值。时间 O(log(m+n))，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    private int kth(int[] a, int[] b, int k) {
        int i = 0, j = 0, m = a.length, n = b.length;
        while (true) {
            if (i == m) return b[j + k - 1];
            if (j == n) return a[i + k - 1];
            if (k == 1) return Math.min(a[i], b[j]);
            int x = Math.min(m, i + k / 2), y = Math.min(n, j + k / 2);
            if (a[x - 1] <= b[y - 1]) {
                k -= x - i;
                i = x;
            } else {
                k -= y - j;
                j = y;
            }
        }
    }
    public double findMedianSortedArrays(int[] nums1, int[] nums2) {
        int n = nums1.length + nums2.length, k = (n + 1) / 2;
        double x = kth(nums1, nums2, k);
        if (n % 2 == 1) return x;
        return (x + kth(nums1, nums2, k + 1)) / 2;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 15,875 组输入用于[专项测试](../check_ordered.py)。在 Hot 100 目录运行 `python3 -B check_ordered.py --only 4` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
