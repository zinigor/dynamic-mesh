# Menu to pick a demo. Each button swaps in the demo's scene.
extends Control


func _ready() -> void:
	var bg := ColorRect.new()
	bg.color = Color(0.055, 0.063, 0.08)
	bg.set_anchors_preset(Control.PRESET_FULL_RECT)
	add_child(bg)

	var center := CenterContainer.new()
	center.set_anchors_preset(Control.PRESET_FULL_RECT)
	add_child(center)

	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 14)
	center.add_child(box)

	var title := Label.new()
	title.text = "dynamic-mesh — soft body demos"
	title.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	box.add_child(title)

	_add(box, "Push  ·  elastic dents + plasticity", "res://main.tscn")
	_add(box, "Demo A  ·  tethered ball (push & return)", "res://demo_tethered.tscn")
	_add(box, "Demo B  ·  squeeze a ball through a bagel", "res://demo_bagel.tscn")
	_add(box, "Demo C  ·  punch through a flexible bagel", "res://demo_punch.tscn")


func _add(box: VBoxContainer, text: String, scene: String) -> void:
	var b := Button.new()
	b.text = text
	b.custom_minimum_size = Vector2(360, 46)
	b.pressed.connect(func(): get_tree().change_scene_to_file(scene))
	box.add_child(b)
