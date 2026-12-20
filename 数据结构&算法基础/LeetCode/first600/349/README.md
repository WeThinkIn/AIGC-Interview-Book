# 349. 两个数组的交集

简单 · 算法 · [原题](https://leetcode.cn/problems/intersection-of-two-arrays/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../348/README.md) · [下一题](../350/README.md)

求两个数组中都出现的不同整数，结果顺序任意。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/intersection-of-two-arrays/submissions/764045511/) | 57/57 | 1 ms | 36.96% | 19.2 MB | 48.30% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/intersection-of-two-arrays/submissions/764146314/) | 57/57 | 1 ms | 37.36% | 19.1 MB | 83.52% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 在较小数组上建立集合

将较短数组转换为集合，再把较长数组作为可迭代对象交给集合求交，最后把结果转为列表。

### 为什么成立

交集中保留的值在两边都至少出现一次。集合只容纳一份相同的值，因此输出自然去重。

时间复杂度为 `期望 O(m+n)`，辅助空间为 `O(min(m,n))`。

### 边界条件

直接传入另一边的列表即可，不必同时构造两个完整集合。

### Python 3 · 基础解

```python
class Solution:
    def intersection(self, nums1, nums2):
        if len(nums1) > len(nums2):
            nums1, nums2 = nums2, nums1
        return list(set(nums1).intersection(nums2))
```

## 同时去重再取集合交集

将两个输入都转为集合，再用交集运算得到结果。

集合只保留出现过的值，交集同时要求两个集合中都存在，因此每个公共元素都只返回一次。

时间为 期望 O(m+n)，辅助空间为 O(m+n)。多为较长数组额外分配一个集合，换取先去重和批量求交集的便利。

### Python 3 · 对照解

```python
class Solution:
    def intersection(self, nums1, nums2):
        return list(set(nums1) & set(nums2))
```

## C++ 与 Java 的实现细节

题目数值范围是 0 到 1000。先记录第一组出现的值，第二组命中后立即清除标记，保证同一值只输出一次。时间 O(m+n)，标记表大小固定。

### C++

```cpp
class Solution {
public:
    vector<int> intersection(vector<int>& nums1, vector<int>& nums2) {
        bool seen[1001] = {};
        for (int x : nums1)
            seen[x] = true;
        vector<int> out;
        for (int x : nums2)
            if (seen[x]) {
                out.push_back(x);
                seen[x] = false;
            }
        return out;
    }
};
```

### Java

```java
class Solution {
    public int[] intersection(int[] nums1, int[] nums2) {
        boolean[] seen = new boolean[1001];
        for (int x : nums1)
            seen[x] = true;
        int k = 0;
        int[] out = new int[Math.min(1001, Math.min(nums1.length, nums2.length))];
        for (int x : nums2)
            if (seen[x]) {
                out[k++] = x;
                seen[x] = false;
            }
        return Arrays.copyOf(out, k);
    }
}
```

## 本地复核

基础解 通过 2 + 75 组、对照解 通过 2 + 75 组、C++ 通过 2 + 11 组、Java 通过 2 + 11 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
