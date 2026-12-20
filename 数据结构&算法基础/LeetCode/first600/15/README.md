# 15. 三数之和

中等 · 算法 · [原题](https://leetcode.cn/problems/3sum/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../14/README.md) · [下一题](../16/README.md)

找出和为零的所有不同三元组，三个下标不能重复。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/3sum/submissions/764027139/) | 316/316 | 780 ms | 18.69% | 22 MB | 45.43% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/3sum/submissions/764031404/) | 316/316 | 89 ms | 99.97% | 23.6 MB | 5.01% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/3sum/submissions/764167103/) | 316/316 | 51 ms | 71.53% | 28.2 MB | 99.77% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/3sum/submissions/764167168/) | 316/316 | 32 ms | 93.21% | 58.2 MB | 49.44% |

</div>

## 固定首项，再用左右指针消去候选

排序后枚举第一个值 a。另两个值从剩余区间的两端选取。总和偏小就跳过当前左值，偏大就跳过右值，恰好为零时记下并跳过两侧相同值。

### 为什么成立

由于区间有序，和偏小时换成更小的右值只会更小，所以当前左值不可能再产生答案。对称地可以排除右值。用可达最小和、最大和还可提前终止或跳过这一轮。

时间复杂度为 `O(n²)`，辅助空间为 `O(n) 的排序工作区`。

### 边界条件

要求按值去重。三个零可以构成一个答案，排序前去掉所有重复数字会漏解。代码会修改输入顺序。

### Python 3 · 基础解

```python
class Solution:
    def threeSum(self, nums: list[int]) -> list[list[int]]:
        nums.sort()
        triples = []
        for i in range(len(nums) - 2):
            a = nums[i]
            if i and nums[i - 1] == a:
                continue
            if a + nums[i + 1] + nums[i + 2] > 0:
                break
            if a + nums[-1] + nums[-2] < 0:
                continue
            lo, hi = i + 1, len(nums) - 1
            while lo < hi:
                b, c = nums[lo], nums[hi]
                total = a + b + c
                if total == 0:
                    triples.append([a, b, c])
                if total <= 0:
                    while lo < hi and nums[lo] == b:
                        lo += 1
                if total >= 0:
                    while lo < hi and nums[hi] == c:
                        hi -= 1
        return triples
```

## 按符号拆分，用不同数值配对

先统计频数，单独处理三个零和带一个零的三元组。其余答案恰有两个同号数。把正、负数各自的绝对值排序，只枚举不超过对侧最大值的同号数对，查表判断另一侧是否有两者的和。

按两个同号数的绝对值从小到大枚举，每个三元组仅归入一组。若两个数相同，再检查出现次数至少为二。

时间为 期望 O(n+u²)，辅助空间为 O(u)。u 为不同数值的个数。与排序双指针相比，这种写法会多建频数表和集合。重复值多时枚举量会明显减少。

### Python 3 · 对照解

```python
from collections import Counter
from bisect import bisect_right


class Solution:
    def threeSum(self, nums):
        freq = Counter(nums)
        out = []
        if freq[0] >= 3:
            out.append([0, 0, 0])
        positive = sorted(x for x in freq if x > 0)
        negative = sorted(-x for x in freq if x < 0)
        if not negative or not positive:
            return out
        if 0 in freq:
            out.extend([-x, 0, x] for x in positive if -x in freq)
        for side, other, sign in ((positive, negative, 1), (negative, positive, -1)):
            sums = set(other)
            limit = other[-1]
            for i, x in enumerate(side):
                if x + x > limit:
                    break
                if freq[sign * x] >= 2 and x + x in sums:
                    out.append([sign * x, sign * x, -sign * (x + x)])
                stop = bisect_right(side, limit - x, i + 1)
                for y in side[i + 1 : stop]:
                    if x + y in sums:
                        out.append([sign * x, sign * y, -sign * (x + y)])
        return out
```

## C++ 与 Java 的实现细节

排序后固定第一个数，用剩余区间的两端夹逼。先比较最小和最大可达和，过滤无法凑成零的情况。时间 O(n²)，不计结果的空间主要是排序栈。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> threeSum(vector<int>& nums) {
        sort(nums.begin(), nums.end());
        int n = nums.size();
        vector<vector<int>> ans;
        for (int i = 0; i + 2 < n; i++) {
            if (i && nums[i] == nums[i - 1]) continue;
            if (nums[i] + nums[i + 1] + nums[i + 2] > 0) break;
            if (nums[i] + nums[n - 1] + nums[n - 2] < 0) continue;
            int l = i + 1, r = n - 1;
            while (l < r) {
                int sum = nums[i] + nums[l] + nums[r];
                if (sum < 0)
                    ++l;
                else if (sum > 0)
                    --r;
                else {
                    int a = nums[l], b = nums[r];
                    ans.push_back({nums[i], a, b});
                    while (l < r && nums[l] == a) l++;
                    while (l < r && nums[r] == b) r--;
                }
            }
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<List<Integer>> threeSum(int[] nums) {
        Arrays.sort(nums);
        int n = nums.length;
        List<List<Integer>> ans = new ArrayList<>();
        for (int i = 0; i + 2 < n; i++) {
            if (i > 0 && nums[i] == nums[i - 1])
                continue;
            if (nums[i] + nums[i + 1] + nums[i + 2] > 0)
                break;
            if (nums[i] + nums[n - 1] + nums[n - 2] < 0)
                continue;
            int l = i + 1, r = n - 1;
            while (l < r) {
                int sum = nums[i] + nums[l] + nums[r];
                if (sum < 0)
                    ++l;
                else if (sum > 0)
                    --r;
                else {
                    int a = nums[l], b = nums[r];
                    ans.add(Arrays.asList(nums[i], a, b));
                    while (l < r && nums[l] == a) l++;
                    while (l < r && nums[r] == b) r--;
                }
            }
        }
        return ans;
    }
}
```

## 本地复核

基础解 通过 3 + 45 组、对照解 通过 3 + 6446 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
