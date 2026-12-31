	.arch armv8.1-a+crc
	.file	"rich.c"
	.text
	.align	2
	.p2align 4,,11
	.type	mix, %function
mix:
.LFB2:
	.cfi_startproc
	mov	x3, 40041
	mov	x5, 31765
	movk	x3, 0x9cb5, lsl 16
	movk	x5, 0x7f4a, lsl 16
	movk	x3, 0x4544, lsl 32
	eor	x0, x0, x1, lsr 7
	movk	x3, 0xc6f, lsl 48
	movk	x5, 0x79b9, lsl 32
	movk	x5, 0x9e37, lsl 48
	mov	x4, 16963
	umulh	x3, x1, x3
	movk	x4, 0xf, lsl 16
	mul	x0, x0, x5
	sub	x2, x1, x3
	add	x2, x3, x2, lsr 1
	eor	x0, x0, x0, lsl 13
	lsr	x2, x2, 19
	msub	x1, x2, x4, x1
	add	x0, x1, x0
	ret
	.cfi_endproc
.LFE2:
	.size	mix, .-mix
	.align	2
	.p2align 4,,11
	.weak	weak_hook
	.type	weak_hook, %function
weak_hook:
.LFB0:
	.cfi_startproc
	add	w0, w0, 1
	ret
	.cfi_endproc
.LFE0:
	.size	weak_hook, .-weak_hook
	.align	2
	.p2align 4,,11
	.global	hidden_helper
	.hidden	hidden_helper
	.type	hidden_helper, %function
hidden_helper:
.LFB1:
	.cfi_startproc
	add	w0, w0, w0, lsl 1
	ret
	.cfi_endproc
.LFE1:
	.size	hidden_helper, .-hidden_helper
	.align	2
	.p2align 4,,11
	.global	atomic_add
	.type	atomic_add, %function
atomic_add:
.LFB3:
	.cfi_startproc
	ldaddal	x1, x0, [x0]
	ret
	.cfi_endproc
.LFE3:
	.size	atomic_add, .-atomic_add
	.align	2
	.p2align 4,,11
	.global	atomic_xchg
	.type	atomic_xchg, %function
atomic_xchg:
.LFB4:
	.cfi_startproc
	swpal	w1, w0, [x0]
	ret
	.cfi_endproc
.LFE4:
	.size	atomic_xchg, .-atomic_xchg
	.align	2
	.p2align 4,,11
	.global	atomic_cas
	.type	atomic_cas, %function
atomic_cas:
.LFB5:
	.cfi_startproc
	ldr	x4, [x1]
	mov	x3, x4
	casal	x3, x2, [x0]
	cmp	x3, x4
	cset	w0, eq
	beq	.L8
	str	x3, [x1]
.L8:
	ret
	.cfi_endproc
.LFE5:
	.size	atomic_cas, .-atomic_cas
	.align	2
	.p2align 4,,11
	.global	atomic_or8
	.type	atomic_or8, %function
atomic_or8:
.LFB6:
	.cfi_startproc
	ldsetlb	w1, w0, [x0]
	ret
	.cfi_endproc
.LFE6:
	.size	atomic_or8, .-atomic_or8
	.align	2
	.p2align 4,,11
	.global	atomic_and16
	.type	atomic_and16, %function
atomic_and16:
.LFB7:
	.cfi_startproc
	and	w1, w1, 65535
	mvn	w2, w1
	ldclrah	w2, w2, [x0]
	and	w0, w1, w2
	ret
	.cfi_endproc
.LFE7:
	.size	atomic_and16, .-atomic_and16
	.align	2
	.p2align 4,,11
	.global	atomic_store
	.type	atomic_store, %function
atomic_store:
.LFB8:
	.cfi_startproc
	stlr	x1, [x0]
	ret
	.cfi_endproc
.LFE8:
	.size	atomic_store, .-atomic_store
	.align	2
	.p2align 4,,11
	.global	atomic_load
	.type	atomic_load, %function
atomic_load:
.LFB9:
	.cfi_startproc
	ldar	x0, [x0]
	ret
	.cfi_endproc
.LFE9:
	.size	atomic_load, .-atomic_load
	.align	2
	.p2align 4,,11
	.global	barrier
	.type	barrier, %function
barrier:
.LFB10:
	.cfi_startproc
	dmb	ish
	ret
	.cfi_endproc
.LFE10:
	.size	barrier, .-barrier
	.align	2
	.p2align 4,,11
	.global	classify
	.type	classify, %function
classify:
.LFB11:
	.cfi_startproc
	cmp	w0, 4
	beq	.L15
	ble	.L30
	cmp	w0, 7
	beq	.L21
	bgt	.L22
	cmp	w0, 5
	beq	.L23
	mov	w0, 18
	ret
	.p2align 2,,3
.L30:
	cmp	w0, 2
	beq	.L17
	cmp	w0, 3
	beq	.L18
	cbz	w0, .L25
	cmp	w0, 1
	bne	.L29
	b	external_fn
	.p2align 2,,3
.L25:
	mov	w0, 10
	ret
	.p2align 2,,3
.L23:
	mrs	x1, tpidr_el0
	stp	x29, x30, [sp, -16]!
	.cfi_def_cfa_offset 16
	.cfi_offset 29, -16
	.cfi_offset 30, -8
	mov	x29, sp
	adrp	x0, :tlsdesc:tls_value
	ldr	x2, [x0, #:tlsdesc_lo12:tls_value]
	add	x0, x0, :tlsdesc_lo12:tls_value
	.tlsdesccall	tls_value
	blr	x2
	ldr	w0, [x1, x0]
	ldp	x29, x30, [sp], 16
	.cfi_restore 30
	.cfi_restore 29
	.cfi_def_cfa_offset 0
	add	w0, w0, 3
	ret
	.p2align 2,,3
.L22:
	cmp	w0, 9
	bne	.L29
	adrp	x0, :got:external_counter
	ldr	x0, [x0, :got_lo12:external_counter]
	ldr	w0, [x0]
	ret
	.p2align 2,,3
.L21:
	b	weak_hook
	.p2align 2,,3
.L15:
	adrp	x0, .LANCHOR1+32
	ldr	w0, [x0, #:lo12:.LANCHOR1+32]
	ret
	.p2align 2,,3
.L18:
	adrp	x0, :got:global_value
	ldr	x0, [x0, :got_lo12:global_value]
	ldr	w1, [x0]
	lsl	w0, w1, 3
	sub	w0, w0, w1
	ret
	.p2align 2,,3
.L17:
	adrp	x1, .LANCHOR0
	ldr	w0, [x1, #:lo12:.LANCHOR0]
	add	w2, w0, 1
	str	w2, [x1, #:lo12:.LANCHOR0]
	ret
	.p2align 2,,3
.L29:
	mov	w0, -1
	ret
	.cfi_endproc
.LFE11:
	.size	classify, .-classify
	.section	.rodata.str1.8,"aMS",@progbits,1
	.align	3
.LC0:
	.string	"many"
	.text
	.align	2
	.p2align 4,,11
	.global	name_of
	.type	name_of, %function
name_of:
.LFB12:
	.cfi_startproc
	cmp	w0, 3
	bhi	.L33
	adrp	x1, .LANCHOR2
	add	x1, x1, :lo12:.LANCHOR2
	ldr	x0, [x1, w0, uxtw 3]
	ret
	.p2align 2,,3
.L33:
	adrp	x0, .LC0
	add	x0, x0, :lo12:.LC0
	ret
	.cfi_endproc
.LFE12:
	.size	name_of, .-name_of
	.align	2
	.p2align 4,,11
	.global	walk
	.type	walk, %function
walk:
.LFB13:
	.cfi_startproc
	mov	x6, x0
	mov	x0, x1
	cbnz	x6, .L45
	ret
	.p2align 2,,3
.L55:
	ldrb	w1, [x6, 20]
	cmp	w1, 120
	beq	.L53
	ldr	x1, [x6, 8]
	ldr	x6, [x6]
	sub	x0, x0, x1, asr 3
	cbz	x6, .L54
.L45:
	ldr	w1, [x6, 16]
	tbz	x1, 7, .L55
	stp	x29, x30, [sp, -16]!
	.cfi_def_cfa_offset 16
	.cfi_offset 29, -16
	.cfi_offset 30, -8
	mov	x29, sp
.L47:
	ldr	x1, [x6, 8]
	bl	mix
.L37:
	ldr	x6, [x6]
	cbz	x6, .L56
.L39:
	ldr	w1, [x6, 16]
	tbnz	x1, 7, .L47
	ldrb	w1, [x6, 20]
	cmp	w1, 120
	beq	.L57
	ldr	x1, [x6, 8]
	ldr	x6, [x6]
	sub	x0, x0, x1, asr 3
	cbnz	x6, .L39
.L56:
	ldp	x29, x30, [sp], 16
	.cfi_remember_state
	.cfi_restore 30
	.cfi_restore 29
	.cfi_def_cfa_offset 0
	ret
	.p2align 2,,3
.L57:
	.cfi_restore_state
	ldrb	w1, [x6, 24]
	add	x0, x0, x1
	b	.L37
	.p2align 2,,3
.L53:
	.cfi_def_cfa_offset 0
	.cfi_restore 29
	.cfi_restore 30
	ldrb	w1, [x6, 24]
	ldr	x6, [x6]
	add	x0, x0, x1
	cbnz	x6, .L45
.L54:
	ret
	.cfi_endproc
.LFE13:
	.size	walk, .-walk
	.align	2
	.p2align 4,,11
	.global	sum_array
	.type	sum_array, %function
sum_array:
.LFB14:
	.cfi_startproc
	cbz	x1, .L61
	mov	x2, 0
	mov	x3, 0
	.p2align 3,,7
.L60:
	ldr	x4, [x0, x2, lsl 3]
	add	x2, x2, 1
	madd	x3, x2, x4, x3
	cmp	x2, x1
	bne	.L60
	adrp	x0, :got:global_array
	ldr	x0, [x0, :got_lo12:global_array]
	ldr	x0, [x0, 16]
	add	x0, x3, x0
	ret
	.p2align 2,,3
.L61:
	adrp	x0, :got:global_array
	ldr	x0, [x0, :got_lo12:global_array]
	mov	x3, 0
	ldr	x0, [x0, 16]
	add	x0, x3, x0
	ret
	.cfi_endproc
.LFE14:
	.size	sum_array, .-sum_array
	.align	2
	.p2align 4,,11
	.global	divmod
	.type	divmod, %function
divmod:
.LFB15:
	.cfi_startproc
	sdiv	x5, x0, x1
	asr	x7, x0, 63
	umulh	x6, x0, x1
	udiv	w4, w2, w3
	madd	x6, x7, x1, x6
	msub	x1, x5, x1, x0
	msub	w3, w4, w3, w2
	add	x5, x5, x1
	add	x4, x5, w4, uxtw
	sub	x4, x4, x3
	add	x0, x4, x6
	ret
	.cfi_endproc
.LFE15:
	.size	divmod, .-divmod
	.align	2
	.p2align 4,,11
	.global	bits
	.type	bits, %function
bits:
.LFB16:
	.cfi_startproc
	neg	w3, w1
	orr	x2, x0, 1
	rev	w4, w0
	lsr	x1, x0, x1
	lsl	x0, x0, x3
	orr	w1, w0, w1
	rbit	x0, x2
	clz	x3, x2
	clz	x0, x0
	eor	w1, w1, w4
	eor	w0, w0, w3
	eor	w0, w1, w0
	ret
	.cfi_endproc
.LFE16:
	.size	bits, .-bits
	.align	2
	.p2align 4,,11
	.global	select_min
	.type	select_min, %function
select_min:
.LFB17:
	.cfi_startproc
	cmp	w0, w2
	csel	w0, w0, w2, le
	cmp	w0, w1
	csel	w0, w0, w1, le
	ret
	.cfi_endproc
.LFE17:
	.size	select_min, .-select_min
	.align	2
	.p2align 4,,11
	.global	is_between
	.type	is_between, %function
is_between:
.LFB18:
	.cfi_startproc
	cmp	w0, w1
	ccmp	w0, w2, 2, cs
	cset	w0, ls
	ret
	.cfi_endproc
.LFE18:
	.size	is_between, .-is_between
	.align	2
	.p2align 4,,11
	.global	fill
	.type	fill, %function
fill:
.LFB19:
	.cfi_startproc
	and	w1, w1, 255
	cbz	x2, .L67
	b	memset
	.p2align 2,,3
.L67:
	ret
	.cfi_endproc
.LFE19:
	.size	fill, .-fill
	.align	2
	.p2align 4,,11
	.global	copy_big
	.type	copy_big, %function
copy_big:
.LFB20:
	.cfi_startproc
	mov	x1, x0
	stp	x29, x30, [sp, -16]!
	.cfi_def_cfa_offset 16
	.cfi_offset 29, -16
	.cfi_offset 30, -8
	mov	x2, 4096
	adrp	x0, :got:big_buffer
	ldr	x0, [x0, :got_lo12:big_buffer]
	mov	x29, sp
	bl	memcpy
	mrs	x2, tpidr_el0
	adrp	x0, :tlsdesc:tls_zero
	ldr	x1, [x0, #:tlsdesc_lo12:tls_zero]
	add	x0, x0, :tlsdesc_lo12:tls_zero
	.tlsdesccall	tls_zero
	blr	x1
	ldr	x1, [x2, x0]
	add	x1, x1, 1
	str	x1, [x2, x0]
	ldp	x29, x30, [sp], 16
	.cfi_restore 30
	.cfi_restore 29
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE20:
	.size	copy_big, .-copy_big
	.section	.rodata.str1.8
	.align	3
.LC1:
	.string	"%s: %ld (%d args) %s\n"
	.text
	.align	2
	.p2align 4,,11
	.global	report
	.type	report, %function
report:
.LFB21:
	.cfi_startproc
	sub	sp, sp, #144
	.cfi_def_cfa_offset 144
	adrp	x8, :got:__stack_chk_guard
	ldr	x8, [x8, :got_lo12:__stack_chk_guard]
	stp	x29, x30, [sp, 48]
	.cfi_offset 29, -96
	.cfi_offset 30, -88
	add	x29, sp, 48
	stp	x19, x20, [sp, 64]
	.cfi_offset 19, -80
	.cfi_offset 20, -72
	mov	w20, w1
	add	x1, sp, 96
	str	x21, [sp, 80]
	.cfi_offset 21, -64
	mov	x21, x0
	stp	x2, x3, [sp, 96]
	stp	x4, x5, [sp, 112]
	stp	x6, x7, [sp, 128]
	mov	w6, -48
	ldr	x0, [x8]
	str	x0, [sp, 40]
	mov	x0, 0
	str	x1, [sp, 24]
	add	x0, sp, 144
	stp	x0, x0, [sp, 8]
	stp	w6, wzr, [sp, 32]
	cmp	w20, 0
	ble	.L78
	mov	x5, x0
	mov	w4, 0
	mov	x19, 0
	.p2align 3,,7
.L76:
	tbnz	w6, #31, .L73
.L81:
	mov	x2, x5
	add	x5, x5, 8
.L74:
	ldr	x2, [x2]
	add	w4, w4, 1
	add	x19, x19, x2
	cmp	w20, w4
	bne	.L76
.L72:
	mov	w0, w20
	bl	name_of
	mov	w3, w20
	mov	x2, x19
	mov	x1, x21
	mov	x4, x0
	adrp	x0, .LC1
	add	x0, x0, :lo12:.LC1
	bl	printf
	adrp	x1, :got:__stack_chk_guard
	ldr	x1, [x1, :got_lo12:__stack_chk_guard]
	ldr	x3, [sp, 40]
	ldr	x2, [x1]
	subs	x3, x3, x2
	mov	x2, 0
	bne	.L82
	ldp	x29, x30, [sp, 48]
	ldp	x19, x20, [sp, 64]
	ldr	x21, [sp, 80]
	add	sp, sp, 144
	.cfi_remember_state
	.cfi_restore 29
	.cfi_restore 30
	.cfi_restore 21
	.cfi_restore 19
	.cfi_restore 20
	.cfi_def_cfa_offset 0
	ret
	.p2align 2,,3
.L73:
	.cfi_restore_state
	add	w3, w6, 8
	cmp	w3, 0
	ble	.L75
	mov	w6, w3
	b	.L81
	.p2align 2,,3
.L75:
	add	x2, x0, w6, sxtw
	mov	w6, w3
	b	.L74
	.p2align 2,,3
.L78:
	mov	x19, 0
	b	.L72
.L82:
	bl	__stack_chk_fail
	.cfi_endproc
.LFE21:
	.size	report, .-report
	.align	2
	.p2align 4,,11
	.global	apply
	.type	apply, %function
apply:
.LFB22:
	.cfi_startproc
	mov	x2, x0
	mov	w0, w1
	cbz	x2, .L84
	mov	x16, x2
	br	x16
	.p2align 2,,3
.L84:
	b	weak_hook
	.cfi_endproc
.LFE22:
	.size	apply, .-apply
	.align	2
	.p2align 4,,11
	.global	tail
	.type	tail, %function
tail:
.LFB23:
	.cfi_startproc
	add	w0, w0, 1
	b	external_fn
	.cfi_endproc
.LFE23:
	.size	tail, .-tail
	.section	.text.startup,"ax",@progbits
	.align	2
	.p2align 4,,11
	.type	init, %function
init:
.LFB24:
	.cfi_startproc
	adrp	x2, .LANCHOR0
	adrp	x0, .LANCHOR1+56
	adrp	x1, :got:global_value
	ldr	x1, [x1, :got_lo12:global_value]
	mov	w3, 5
	str	x1, [x0, #:lo12:.LANCHOR1+56]
	str	w3, [x2, #:lo12:.LANCHOR0]
	ret
	.cfi_endproc
.LFE24:
	.size	init, .-init
	.section	.init_array,"aw"
	.align	3
	.xword	init
	.global	tls_zero
	.global	tls_value
	.global	big_buffer
	.global	global_array
	.global	global_value
	.section	.rodata.str1.8
	.align	3
.LC2:
	.string	"zero"
	.align	3
.LC3:
	.string	"one"
	.align	3
.LC4:
	.string	"two"
	.align	3
.LC5:
	.string	"three"
	.data
	.align	3
	.set	.LANCHOR1,. + 0
	.type	table, %object
	.size	table, 128
table:
	.xword	1
	.xword	2
	.xword	3
	.xword	5
	.xword	8
	.xword	13
	.zero	80
	.type	global_array, %object
	.size	global_array, 32
global_array:
	.xword	-1
	.xword	2
	.xword	-3
	.xword	4
	.type	global_value, %object
	.size	global_value, 4
global_value:
	.word	42
	.bss
	.align	3
	.set	.LANCHOR0,. + 0
	.type	bss_counter, %object
	.size	bss_counter, 4
bss_counter:
	.zero	4
	.zero	4
	.type	big_buffer, %object
	.size	big_buffer, 4096
big_buffer:
	.zero	4096
	.section	.data.rel.ro.local,"aw"
	.align	3
	.set	.LANCHOR2,. + 0
	.type	names, %object
	.size	names, 32
names:
	.xword	.LC2
	.xword	.LC3
	.xword	.LC4
	.xword	.LC5
	.section	.tbss,"awT",@nobits
	.align	3
	.type	tls_zero, %object
	.size	tls_zero, 8
tls_zero:
	.zero	8
	.section	.tdata,"awT",@progbits
	.align	2
	.type	tls_value, %object
	.size	tls_value, 4
tls_value:
	.word	7
	.ident	"GCC: (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0"
	.section	.note.GNU-stack,"",@progbits
